"""ACP — Ostro's agents in other programs, such as an editor, over standard input and output.

    server = ACPServer(agent=lambda root: coder, plugins=lambda root: [LocalWorkspace(root=root)])
    asyncio.run(server.serve())

The program starts this one, opens a session for each conversation, and shows what a run does as it
does it. ``Approvals(review=ACPSession.review)`` has it ask its user about a tool call.
"""

import asyncio
import json
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, ClassVar

import acp
from acp import schema

from ostro.core.agent import Agent
from ostro.core.events import RunTool
from ostro.core.kernel import BasePlugin
from ostro.core.messages import (
    File,
    StopReason,
    Text,
    Thinking,
    ToolCall,
    ToolResult,
    Usage,
)
from ostro.core.run import Run
from ostro.core.session import Entry, Session
from ostro.lib.exceptions import OstroException, SignInError
from ostro.protocols.acp.toolset import Toolset


class ACPSession(Session):
    """One conversation another program has with an agent, which shows it to its user.

    Attributes:
        choices: What a user is offered when asked about a tool call.
        stops: What the program is told of a reply that ended early, by why it did.
    """

    choices: ClassVar[dict[str, str]] = {
        "allow_once": "Allow",
        "allow_always": "Always allow this tool here",
        "reject_once": "Reject",
    }
    stops: ClassVar[dict[StopReason | None, str]] = {
        StopReason.MAX_TOKENS: "max_tokens",
        StopReason.REFUSAL: "refusal",
    }

    def __init__(self, name: str, agent: Agent[Any], client: acp.Client) -> None:
        """Describe the session, without opening it.

        Args:
            name: Its id, which the agent's store keeps it under.
            agent: The agent it is with.
            client: The program, as its connection reaches it.
        """
        super().__init__(name, agent)
        self.client = client
        self.allowed: set[str] = set()

    async def prompt(self, said: list[Text | File]) -> str:
        """Give the agent what the user said, and return why it stopped.

        Said while a run goes, it joins that run, and is answered when the run is.

        Raises:
            RequestError: The run failed.
        """
        run = await self.send(said)
        assert self.turn is not None
        try:
            await asyncio.shield(self.turn)
        except asyncio.CancelledError:
            self.stop()
            raise
        except OstroException as error:
            signing_in = isinstance(error, SignInError)
            kind = acp.RequestError.auth_required if signing_in else acp.RequestError.internal_error
            raise acp.RequestError(kind().code, str(error)) from error
        if run.stopped:
            return "cancelled"
        return self.stops.get(run.added[-1].stop, "end_turn")

    async def work(self, run: Run[Any]) -> None:
        """Take ``run`` to its end, then tell the program how full the context is."""
        await super().work(run)
        window = self.agent.provider.context_window
        if window is not None:
            cost = sum((message.spent for message in run.messages), Usage()).cost_usd
            await self.client.session_update(self.name, schema.UsageUpdate(
                used=run.context_tokens,
                size=window,
                cost=None if cost is None else schema.Cost(amount=cost, currency="USD"),
            ))

    async def show(self, entry: Entry) -> None:
        """Show ``entry``, but for what the user says, which the program has."""
        if not entry.user:
            await super().show(entry)

    async def tell(self, entry: Entry) -> None:
        """Send the program one entry of the conversation."""
        update: Any = None
        match entry.part:
            case Text() | File() as part if entry.user:
                update = schema.UserMessageChunk(content=Toolset.block(part))
            case Text(text=str(text)) as part if text:
                update = schema.AgentMessageChunk(content=Toolset.block(part))
            case Thinking(text=str(text)) if text:
                update = schema.AgentThoughtChunk(content=Toolset.block(Text(text=text)))
            case ToolCall() as part:
                update = schema.ToolCallStart(**self.described(part), status="in_progress")
            case ToolResult() as part:
                update = schema.ToolCallProgress(
                    tool_call_id=part.call_id,
                    status="failed" if part.is_error else "completed",
                    content=[
                        schema.ContentToolCallContent(content=Toolset.block(held))
                        for held in part.content
                    ],
                    raw_output=part.data,
                )
        if update is not None:
            await self.client.session_update(self.name, update)

    def described(self, call: ToolCall, run: Run[Any] | None = None) -> dict[str, Any]:
        """Return what a call is, for the program to show: ``run``'s, or one of the latest run's."""
        run = run or self.run
        tool = run.tool(call.name) if run else None
        try:
            given = json.loads(call.arguments or "{}")
        except ValueError:
            given = call.arguments
        return {
            "tool_call_id": call.id,
            "title": call.name,
            "name": call.name,
            "kind": "read" if tool is not None and tool.reads_only else "other",
            "raw_input": given,
        }

    @staticmethod
    async def review(event: RunTool) -> str | None:
        """Ask the user of the program a run is shown in about a call: what ``Approvals`` takes.

        Returns:
            None when the call may run, or why not, for the model.

        Raises:
            ServiceUnavailableError: The run is not one that ``ACPServer`` started.
        """
        return await event.run.context.get(ACPSession).decide(event)

    async def decide(self, event: RunTool) -> str | None:
        """Ask the program's user about a call, unless they allowed its tool in this session."""
        name = event.call.name
        if name in self.allowed:
            return None
        answer = await self.client.request_permission(
            session_id=self.name,
            tool_call=schema.ToolCallUpdate(**self.described(event.call, event.run)),
            options=[
                schema.PermissionOption(option_id=kind, name=label, kind=kind)
                for kind, label in self.choices.items()
            ],
        )
        chosen = getattr(answer.outcome, "option_id", None)
        if chosen == "allow_always":
            self.allowed.add(name)
        return None if chosen in ("allow_once", "allow_always") else "The user did not allow it."


class ACPServer:
    """Serves an agent to a program that speaks the Agent Client Protocol, such as an editor.

    The program chooses the folder of each session, and may give it MCP servers of the user's. An
    agent with a store has its sessions kept, so the program can open one again later.
    """

    def __init__(
        self,
        agent: Callable[[Path], Agent[Any]],
        plugins: Callable[[Path], Sequence[BasePlugin]] = lambda root: (),
    ) -> None:
        """Set up what is served.

        Args:
            agent: Returns the agent of a session, from the folder it works in. It is also called
                once with this process's own folder, for what to tell the program of it.
            plugins: Returns the plugins of a session, new ones each time, from the same folder.
        """
        self.agent, self.plugins = agent, plugins
        self.sessions: dict[str, ACPSession] = {}
        self.client: Any = None

    async def serve(self) -> None:
        """Serve on this process's standard input and output, until the input ends.

        Nothing else in the process may write to its standard output.
        """
        try:
            await acp.run_agent(self)  # type: ignore[arg-type]
        finally:
            for name in list(self.sessions):
                await self.close_session(name)

    def on_connect(self, client: acp.Client) -> None:
        """Keep how to reach the program."""
        self.client = client

    async def initialize(self, protocol_version: int, **_: Any) -> schema.InitializeResponse:
        """Tell the program what the agent can do."""
        agent = self.agent(Path.cwd())
        kept = agent.store is not None
        return schema.InitializeResponse(
            protocol_version=acp.PROTOCOL_VERSION,
            agent_info=schema.Implementation(name=agent.name, version="0"),
            agent_capabilities=schema.AgentCapabilities(
                load_session=kept,
                prompt_capabilities=schema.PromptCapabilities(image=True, embedded_context=True),
                mcp_capabilities=schema.McpCapabilities(http=True),
                session_capabilities=schema.SessionCapabilities(
                    resume=schema.SessionResumeCapabilities() if kept else None,
                    close=schema.SessionCloseCapabilities(),
                ),
            ),
        )

    async def open(self, name: str, cwd: str, servers: Sequence[Any] | None) -> ACPSession:
        """Open the session ``name`` in the folder ``cwd``, in place of one open by that name."""
        root = Path(cwd)
        agent = self.agent(root)
        tools = [*agent.tools, *(Toolset.server(server) for server in servers or ())]
        session = ACPSession(name, agent.model_copy(update={"tools": tools}), self.client)
        await self.close_session(name)
        await session.open(self.plugins(root))
        self.sessions[name] = session
        return session

    async def new_session(
        self, cwd: str, mcp_servers: Sequence[Any] | None = None, **_: Any,
    ) -> schema.NewSessionResponse:
        """Start a session."""
        session = await self.open(f"acp-{uuid.uuid4().hex}", cwd, mcp_servers)
        return schema.NewSessionResponse(session_id=session.name)

    async def saved(
        self, name: str, cwd: str, servers: Sequence[Any] | None,
    ) -> ACPSession:
        """Open a session from before, and return it.

        Raises:
            RequestError: The agent's store has none by that name.
        """
        session = await self.open(name, cwd, servers)
        if not session.transcript:
            await self.close_session(name)
            raise acp.RequestError.resource_not_found(name)
        return session

    async def load_session(
        self, cwd: str, session_id: str, mcp_servers: Sequence[Any] | None = None, **_: Any,
    ) -> schema.LoadSessionResponse:
        """Go on with a session from before, and show the program its conversation."""
        session = await self.saved(session_id, cwd, mcp_servers)
        for entry in session.transcript:
            await session.tell(entry)
        return schema.LoadSessionResponse()

    async def resume_session(
        self, session_id: str, cwd: str, mcp_servers: Sequence[Any] | None = None, **_: Any,
    ) -> schema.ResumeSessionResponse:
        """Go on with a session from before, whose conversation the program has."""
        await self.saved(session_id, cwd, mcp_servers)
        return schema.ResumeSessionResponse()

    async def prompt(
        self, session_id: str, prompt: Sequence[Any], **_: Any,
    ) -> schema.PromptResponse:
        """Run the session's agent on a prompt, and answer once it stops.

        Raises:
            RequestError: No such session is open, or the run failed.
        """
        if session_id not in self.sessions:
            raise acp.RequestError.resource_not_found(session_id)
        said = [Toolset.part(block) for block in prompt]
        return schema.PromptResponse(stop_reason=await self.sessions[session_id].prompt(said))

    async def cancel(self, session_id: str, **_: Any) -> None:
        """Stop what the session is doing."""
        if session_id in self.sessions:
            self.sessions[session_id].stop()

    async def close_session(self, session_id: str, **_: Any) -> schema.CloseSessionResponse:
        """Stop a session, and free what it holds. A kept one can be opened again."""
        session = self.sessions.pop(session_id, None)
        if session is not None:
            await session.close()
        return schema.CloseSessionResponse()
