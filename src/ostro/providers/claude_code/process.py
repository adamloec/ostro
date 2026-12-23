"""ClaudeCodeProcess — one run's Claude Code program, held to Ostro's loop.

Claude Code has a loop of its own: it asks its model for a reply, runs the reply's tool calls,
and asks again. The run stays in charge through its hooks, which Claude Code waits for:

- Before a built-in tool runs, it waits until the run has performed the call as far as its core.
  A call a plugin refuses never runs.
- After the tool has run, it waits until every plugin has seen the result, and takes the result
  as they left it.
- An agent's own tool runs in Ostro, and Claude Code is given its result.
- After a reply's calls are done, it waits until the run asks for the next reply.

When the run ends, each hook still waiting tells Claude Code to stop there. One that was only
dropped would let it go on, and send its model what the run had held back.
"""

import asyncio
import base64
import json
import shutil
from collections import defaultdict
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import suppress
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Self

from ostro.core.messages import Chunk, File, Role, Text, ToolCall, ToolResult
from ostro.core.prompt import Prompt, ToolSpec
from ostro.core.tools import Tool
from ostro.lib.exceptions import OstroException, ProviderError
from ostro.providers.claude_code.builtin import BuiltIn

if TYPE_CHECKING:
    from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient, ResultMessage
    from mcp.server import Server

    from ostro.providers.claude_code.agent import ClaudeCodeRun


def pending[R]() -> asyncio.Future[R]:
    """Return a future of the running loop."""
    return asyncio.get_running_loop().create_future()


@dataclass
class HeldCall:
    """One tool call, as Claude Code and the run each get to their part of it.

    Attributes:
        made: The arguments as the model wrote them.
        allowed: Holds the call as the plugins left it, once the run lets a built-in tool run.
        ran: What the built-in tool returned, once Claude Code has run it.
        settled: What the model is to read, once the run has performed the call.
        replaced: The text the plugins put in place of what a built-in tool returned.
    """

    made: str = ""
    allowed: asyncio.Future[ToolCall] = field(default_factory=pending)
    ran: asyncio.Future[ToolResult] = field(default_factory=pending)
    settled: asyncio.Future[ToolResult] = field(default_factory=pending)
    replaced: str | None = None

    def taken(self, reads: str) -> bool:
        """Whether ``reads``, what the model is about to read, is what the plugins put in place.

        It holds each line they put in, and not the longest line they took out. Claude Code adds
        words of its own, such as line numbers, so the two are not the same text.
        """
        if self.replaced is None:
            return True
        had = "\n".join(p.text for p in self.ran.result().content if isinstance(p, Text))
        lines = [line.strip() for line in had.splitlines()]
        gone = max((line for line in lines if line not in self.replaced), key=len, default=None)
        put = all(line.strip() in reads for line in self.replaced.splitlines())
        return put and (gone is None or gone not in reads)


class ClaudeCodeProcess:
    """The Claude Code program behind one run, started at its first reply.

    Attributes:
        server: The name Claude Code knows the agent's own tools by.
        answering: The tool Claude Code has its model give a typed answer with.
        patience: How long, in seconds, Claude Code waits for a hook: a person may be deciding.
        stopping: What a hook answers for Claude Code to stop there, with no other request.
        quiet: What keeps Claude Code to what the run sees: no work left running in the
            background, no memory of its own, no change of model when a reply is refused, every
            tool listed from the start, and no limit on how long an agent's own tool may take.
    """

    server: ClassVar[str] = "ostro"
    answering: ClassVar[str] = "StructuredOutput"
    patience: ClassVar[int] = 1_000_000
    stopping: ClassVar[dict[str, Any]] = {
        "continue": False, "stopReason": "The run was stopped.",
    }
    quiet: ClassVar[dict[str, str]] = {
        "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS": "1",
        "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
        "CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK": "1",
        "CLAUDE_CODE_MCP_TOOL_IDLE_TIMEOUT": "0",
        "ENABLE_TOOL_SEARCH": "false",
    }

    def __init__(self, run: ClaudeCodeRun[Any]) -> None:
        self.run = run
        self.builtin = BuiltIn.all()
        self.calls: defaultdict[str, HeldCall] = defaultdict(HeldCall)
        self.events: asyncio.Queue[dict[str, Any] | ResultMessage | Exception] = asyncio.Queue()
        self.asked: asyncio.Queue[str] = asyncio.Queue()
        self.fixed: Prompt | None = None
        self.client: ClaudeSDKClient | None = None
        self.listening: asyncio.Task[None] | None = None
        self.failure: Exception | None = None
        self.calling = False

    async def __aenter__(self) -> Self:
        self.over: asyncio.Future[None] = pending()
        return self

    async def __aexit__(self, *_: object) -> None:
        """Stop the program, and whatever its tools are running."""
        self.over.set_result(None)
        if self.listening is not None:
            self.listening.cancel()
            with suppress(asyncio.CancelledError):
                await self.listening

    # What the run does.

    async def stream(self, prompt: Prompt) -> AsyncGenerator[Chunk]:
        """Have Claude Code ask its model for the next reply, and yield the reply as it streams.

        The first request starts the program with the prompt's settings. A later one gives it
        what the prompt says after the latest reply, besides the results of the calls, which it
        has.

        Raises:
            ProviderError: Claude Code could not start, its model's API refused the request or
                broke off the reply, or a later prompt changes what is fixed when it starts or
                adds a file, which Claude Code cannot take between replies.
            SignInError: Claude Code is missing or not signed in, or would bill another account.
        """
        since = max(
            (at for at, message in enumerate(prompt.messages, 1) if message.role is Role.ASSISTANT),
            default=0,
        )
        said = [
            part
            for message in prompt.messages[since:]
            for part in message.parts
            if message.role is Role.USER and isinstance(part, Text | File)
        ]
        fixed = self.fixing(prompt)
        if self.fixed is None:
            self.fixed = fixed
            self.listening = asyncio.create_task(self.listen(self.options(prompt), said))
            said = []
        elif fixed != self.fixed:
            raise ProviderError(
                "Claude Code takes its instructions, tools and settings once, as a run starts, "
                "and a plugin changed them between replies",
                context={"provider": self.run.agent.provider.name},
                retryable=False,
            )
        elif self.calling:
            words = [part.text for part in said if isinstance(part, Text)]
            if len(words) < len(said):
                raise ProviderError(
                    "Claude Code takes only text between replies, and a plugin added a file",
                    context={"provider": self.run.agent.provider.name},
                    retryable=False,
                )
            self.asked.put_nowait("\n\n".join(words))
            said = []
        async for chunk in self.run.agent.provider.chunks(self.reply(prompt, said)):
            yield chunk

    def runs(self, tool: Tool | None) -> bool:
        """Whether ``tool`` is one of Claude Code's own, rather than the agent's or a plugin's."""
        return tool is not None and tool.function is BuiltIn.elsewhere

    def expect(self, call: ToolCall) -> None:
        """Note ``call`` as the model made it, before any plugin sees it."""
        self.calls[call.id].made = call.arguments

    async def use(self, call: ToolCall) -> ToolResult:
        """Let Claude Code run the built-in tool ``call`` names, and return what it got.

        A plugin that runs a call twice gets the same result again.
        """
        if self.failure is not None:
            raise self.failure
        held = self.calls[call.id]
        if not held.allowed.done():
            held.allowed.set_result(call)
        return await asyncio.shield(held.ran)

    def settle(self, call: ToolCall, result: ToolResult) -> None:
        """Give Claude Code ``result``, which the run's plugins are done with, for its model.

        Raises:
            ProviderError: A plugin changed what a built-in tool returned, and Claude Code has
                no way to take the change, as for a command that failed. Its model never reads
                the result it had.
        """
        held = self.calls[call.id]
        if held.allowed.done() and held.ran.done() and not self.run.stopped:
            ran = held.ran.result()
            if result.content != ran.content:
                held.replaced = self.text(result).strip() or "(nothing)"
                if BuiltIn.changed(ran.data, held.replaced) is None:
                    raise self.unchangeable(call.name)
        held.settled.set_result(result)

    # What Claude Code does.

    async def listen(self, options: ClaudeAgentOptions, said: list[Text | File]) -> None:
        """Run the program from start to stop, passing on what it sends."""
        from claude_agent_sdk import ClaudeSDKClient

        try:
            async with ClaudeSDKClient(options) as client:
                self.client = client
                try:
                    await client.query(self.saying(said))
                    async for message in client.receive_messages():
                        self.hear(message)
                except asyncio.CancelledError:
                    with suppress(Exception):
                        async with asyncio.timeout(1):
                            await client.interrupt()
                    raise
            ended = "Claude Code stopped before the run was done"
            self.fail(ProviderError(ended, context={"provider": self.run.agent.provider.name}))
        except Exception as error:
            failure = ProviderError(
                f"Claude Code failed: {error}", context={"provider": self.run.agent.provider.name},
            )
            failure.__cause__ = error
            self.fail(failure)

    def hear(self, message: Any) -> None:
        """Take in one message: an event of a reply, a tool's result, or the end of a turn.

        The result of a call Claude Code turned down itself, such as one with arguments that do
        not fit, comes only this way.
        """
        from claude_agent_sdk import (
            ResultMessage,
            StreamEvent,
            SystemMessage,
            ToolResultBlock,
            UserMessage,
        )

        match message:
            case StreamEvent(parent_tool_use_id=None, event=event):
                self.events.put_nowait(event)
            case ResultMessage():
                self.events.put_nowait(message)
            case UserMessage(content=[*blocks]):
                for block in blocks:
                    if isinstance(block, ToolResultBlock):
                        content = BuiltIn.content(block.content)
                        self.report(block.tool_use_id, content, is_error=bool(block.is_error))
            case SystemMessage(subtype="init", data=data):
                source = data.get("apiKeySource") or "none"
                if self.run.agent.account.api_key is None and source != "none":
                    self.fail(
                        self.run.agent.account.failure(
                            f"Claude Code would bill an API key ({source}), not the Claude plan "
                            "this account is for. Look in its settings",
                        ),
                    )

    async def reply(
        self, prompt: Prompt, said: list[Text | File],
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield the events of the next reply, with its tool calls named as the run knows them.

        What a typed answer's tool is called with becomes the reply's text. A call in a reply
        that may make none is left out, and never runs. When Claude Code's turn is over, ``said``
        starts another.
        """
        answers: set[int] = set()
        started = stopped = self.calling = False
        while True:
            event = await self.events.get()
            if isinstance(event, Exception):
                raise event
            if not isinstance(event, dict):
                if event.is_error:
                    raise self.refusal(event)
                if said and self.client is not None:
                    await self.client.query(self.saying(said))
                    said = []
                    continue
                if event.structured_output is None:
                    raise ProviderError(
                        "Claude Code ended its turn without a reply",
                        context={"provider": self.run.agent.provider.name},
                    )
                answer = json.dumps(event.structured_output)
                yield {"type": "content_block_start", "index": 0,
                       "content_block": {"type": "text", "text": answer}}
                yield {"type": "message_delta", "delta": {"stop_reason": "end_turn"}}
                return
            match event:
                case {
                    "type": "content_block_start",
                    "index": index,
                    "content_block": {"type": "tool_use", "name": name} as block,
                }:
                    if name == self.answering:
                        answers.add(index)
                        event = {**event, "content_block": {"type": "text", "text": ""}}
                    elif prompt.use_tools:
                        self.calling = True
                        known = name.removeprefix(f"mcp__{self.server}__")
                        event = {**event, "content_block": {**block, "name": known}}
                    else:
                        continue
                    started = True
                case {"type": "content_block_start"}:
                    started = True
                case {
                    "type": "content_block_delta",
                    "index": index,
                    "delta": {"type": "input_json_delta", "partial_json": text},
                } if index in answers:
                    event = {**event, "delta": {"type": "text_delta", "text": text}}
                case {"type": "message_delta", "delta": {"stop_reason": str(reason)}}:
                    stopped = True
                    if reason == "tool_use" and not self.calling:
                        event = {**event, "delta": {"stop_reason": "end_turn"}}
                case {"type": "message_stop"} if stopped:
                    return
                case {"type": "message_stop"} if started:
                    raise ProviderError(
                        "Claude Code's model broke off the reply",
                        context={"provider": self.run.agent.provider.name},
                    )
            yield event

    async def before(self, data: Any, call_id: str | None, _: Any) -> dict[str, Any]:
        """Hold a built-in tool's call until the run lets it run, or refuses it.

        The run lets a tool that only reads go on to Claude Code's own rules, which keep it to
        the folder. Any other it lets run is allowed outright.
        """
        hook: dict[str, Any] = {"hookEventName": "PreToolUse"}
        name = str(data["tool_name"])
        if name == self.answering or name.startswith(f"mcp__{self.server}__"):
            return {"hookSpecificOutput": {**hook, "permissionDecision": "allow"}}
        held = self.calls[str(call_id)]
        if not await self.reached(held.allowed, held.settled):
            return self.stopping
        if not held.allowed.done():
            hook["permissionDecision"] = "deny"
            hook["permissionDecisionReason"] = self.text(held.settled.result())
            return {"hookSpecificOutput": hook}
        call = held.allowed.result()
        if call.arguments != held.made:
            hook["updatedInput"] = json.loads(call.arguments)
        if not self.builtin[name].reads_only:
            hook["permissionDecision"] = "allow"
        return {"hookSpecificOutput": hook}

    async def after(self, data: Any, call_id: str | None, _: Any) -> dict[str, Any]:
        """Give the run what a built-in tool returned, and Claude Code what the run made of it."""
        name = str(data["tool_name"])
        if name == self.answering or name.startswith(f"mcp__{self.server}__"):
            return {}
        failed = data["hook_event_name"] == "PostToolUseFailure"
        response = data["error"] if failed else data["tool_response"]
        held = self.calls[str(call_id)]
        self.report(
            str(call_id), BuiltIn.content(response), is_error=failed, data=response,
        )
        if not await self.reached(held.settled):
            return self.stopping
        if held.replaced is None:
            return {}
        updated = BuiltIn.changed(response, held.replaced)
        return {
            "hookSpecificOutput": {"hookEventName": "PostToolUse", "updatedToolOutput": updated},
        }

    async def between(self, data: Any, _: str | None, __: Any) -> dict[str, Any]:
        """Hold Claude Code, its calls done, until the run asks for the next reply.

        What its model is about to read is checked first: a result a plugin replaced that Claude
        Code did not take fails the run, with nothing sent.
        """
        done = data["tool_calls"]
        for call in done:
            held = self.calls[call["tool_use_id"]]
            content = BuiltIn.content(call.get("tool_response"))
            if not held.taken(self.text(ToolResult(call_id="", content=content))):
                self.fail(self.unchangeable(call["tool_name"]))
                return self.stopping
        if all(call["tool_name"] == self.answering for call in done):
            return {}
        asking = asyncio.ensure_future(self.asked.get())
        if not await self.reached(asking):
            asking.cancel()
            return self.stopping
        said = asking.result()
        hook = {"hookEventName": "PostToolBatch", "additionalContext": said}
        return {"hookSpecificOutput": hook} if said else {}

    # What passes between them.

    async def reached(self, *awaited: asyncio.Future[Any]) -> bool:
        """Wait for any of ``awaited``, and return whether one came before the run was over."""
        await asyncio.wait({*awaited, self.over}, return_when=asyncio.FIRST_COMPLETED)
        return any(future.done() for future in awaited)

    def report(
        self, call_id: str, content: list[Text | File], *, is_error: bool, data: Any = None,
    ) -> None:
        """Note what a built-in tool returned, the first time it is told."""
        ran = self.calls[call_id].ran
        if not ran.done():
            ran.set_result(
                ToolResult(call_id=call_id, content=content, is_error=is_error, data=data),
            )

    def fail(self, error: Exception) -> None:
        """End the reply being read, and every call Claude Code has yet to run, with ``error``."""
        self.failure = self.failure or error
        self.events.put_nowait(self.failure)
        for held in self.calls.values():
            if not held.ran.done():
                held.ran.set_exception(self.failure)
                held.ran.exception()

    def refusal(self, result: ResultMessage) -> OstroException:
        """Return the error a turn ended in: that nobody is signed in, or what the API said."""
        status = result.api_error_status
        said = result.result or "; ".join(result.errors or []) or result.subtype
        account = self.run.agent.account
        if status == 401 or "/login" in said:
            fix = "Sign in with account.sign_in()" if account.api_key is None else "Check the key"
            return account.failure(f"Claude Code is not signed in: {said}. {fix}")
        provider = self.run.agent.provider
        return ProviderError(
            f"Claude Code's model refused the request: {said}",
            context={"provider": provider.name, "status": status},
            retryable=status is None or status in provider.retryable,
        )

    def unchangeable(self, name: str) -> ProviderError:
        """Return the error for a result a plugin changed and Claude Code did not."""
        return ProviderError(
            f"A plugin changed what {name} returned, and Claude Code cannot take the change. Its "
            "model was not shown the result",
            context={"provider": self.run.agent.provider.name, "tool": name},
            retryable=False,
        )

    @staticmethod
    def fixing(prompt: Prompt) -> Prompt:
        """Return the part of ``prompt`` that Claude Code takes once, as it starts."""
        system = [message for message in prompt.messages if message.role is Role.SYSTEM]
        return prompt.model_copy(update={"messages": system, "headers": {}, "use_tools": True})

    @staticmethod
    def text(result: ToolResult) -> str:
        """Return the text of ``result``."""
        return "\n".join(part.text for part in result.content if isinstance(part, Text))

    async def saying(self, said: list[Text | File]) -> AsyncIterator[dict[str, Any]]:
        """Yield the message that gives Claude Code what the user says, text and files."""
        blocks = [self.run.agent.provider.block(part) for part in said]
        yield {
            "type": "user",
            "message": {"role": "user", "content": blocks},
            "parent_tool_use_id": None,
        }

    def options(self, prompt: Prompt) -> ClaudeAgentOptions:
        """Return how Claude Code is started for a run whose first request is ``prompt``.

        Raises:
            SignInError: Claude Code, or the extra that runs it, is not installed.
        """
        agent = self.run.agent
        account = agent.account
        try:
            from claude_agent_sdk import ClaudeAgentOptions, HookMatcher
        except ImportError as error:
            raise account.failure("Install ostro[claude-code] to run Claude Code") from error
        program = shutil.which(account.command)
        if program is None:
            raise account.failure(f"Claude Code was not found. {account.installing}")
        offered = prompt.tools if prompt.use_tools else []
        own = [spec for spec in offered if not self.runs(self.run.tools.get(spec.name))]
        system = "\n\n".join(m.text for m in prompt.messages if m.role is Role.SYSTEM)
        limit = {} if prompt.max_tokens is None else {
            "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(prompt.max_tokens),
        }
        hooks = {
            "PreToolUse": self.before,
            "PostToolUse": self.after,
            "PostToolUseFailure": self.after,
            "PostToolBatch": self.between,
        }
        return ClaudeAgentOptions(
            cli_path=program,
            cwd=agent.root,
            env={**self.quiet, **limit, **account.env},
            model=agent.model,
            effort=prompt.effort.value if prompt.effort else None,
            thinking=(
                {"type": "adaptive", "display": "summarized"} if prompt.show_thinking else None
            ),
            system_prompt={
                "type": "preset",
                "preset": "claude_code",
                **({"append": system} if system else {}),
            },
            output_format=(
                {"type": "json_schema", "schema": prompt.output} if prompt.output else None
            ),
            tools=[spec.name for spec in offered if spec not in own],
            mcp_servers={
                self.server: {"type": "sdk", "name": self.server, "instance": self.serving(own)},
            } if own else {},
            strict_mcp_config=True,
            setting_sources=[],
            verbatim_prompts=True,
            include_partial_messages=True,
            extra_args={"no-session-persistence": None},
            hooks={
                name: [HookMatcher(hooks=[hook], timeout=self.patience, on_failure="block")]
                for name, hook in hooks.items()
            },
        )

    def serving(self, specs: list[ToolSpec]) -> Server[Any]:
        """Return the server that lists the agent's own tools to Claude Code.

        A call to one is given the result the run has for it, once it has performed the call.
        """
        from mcp import types
        from mcp.server import Server

        async def listed(_: Any, __: Any) -> types.ListToolsResult:
            tools = [
                {
                    "name": spec.name,
                    "description": spec.description,
                    "inputSchema": spec.parameters,
                    "annotations": {"readOnlyHint": spec.reads_only},
                }
                for spec in specs
            ]
            return types.ListToolsResult.model_validate({"tools": tools})

        async def called(context: Any, _: Any) -> types.CallToolResult:
            held = self.calls[context.meta["claudecode/toolUseId"]]
            if not await self.reached(held.settled):
                unfinished = {"type": "text", "text": self.run.unfinished}
                return types.CallToolResult.model_validate(
                    {"content": [unfinished], "isError": True},
                )
            result = held.settled.result()
            content = [self.shown(part) for part in result.content]
            return types.CallToolResult.model_validate(
                {"content": content, "isError": result.is_error},
            )

        return Server(self.server, on_list_tools=listed, on_call_tool=called)

    @staticmethod
    def shown(part: Text | File) -> dict[str, Any]:
        """Return ``part`` of an own tool's result as Claude Code takes it: text or an image."""
        if isinstance(part, Text):
            return {"type": "text", "text": part.text}
        if part.written is not None:
            return {"type": "text", "text": part.written}
        if part.data is not None and part.media_type.startswith("image/"):
            data = base64.b64encode(part.data).decode()
            return {"type": "image", "data": data, "mimeType": part.media_type}
        where = f" at {part.url}" if part.url else ""
        return {"type": "text", "text": f"A file that cannot be shown: {part.media_type}{where}"}
