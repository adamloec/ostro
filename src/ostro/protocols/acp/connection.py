"""ACP — an agent that is a program of its own, spoken to over its standard input and output.

    async with ACPConnection(command=["some-agent"], root=project, hear=print) as program:
        session = await program.new()
        done = await program.prompt(session, [Text(text="Why does checkout fail?")])

The program keeps its loop, tools and settings. Ostro prompts it, hears what it does, and can
give it tools of its own over the same connection.
"""

import asyncio
import logging
import os
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import AsyncExitStack
from pathlib import Path
from types import TracebackType
from typing import Any, ClassVar, Self

import acp
from acp import schema

from ostro.core.messages import File, Text
from ostro.lib.exceptions import ACPError
from ostro.protocols.acp.toolset import Toolset


class ACPConnection:
    """A program that speaks the Agent Client Protocol, from when it is entered until it is left.

    What it writes to its standard error is kept off this process's, and the end of it is in the
    context of the error when the program ends early. It is offered neither files nor a terminal:
    it uses its own. A permission it asks for is refused, since what decides about a tool call is
    the run it belongs to.

    Attributes:
        client: How Ostro introduces itself to a program.
        largest: The most bytes one message may hold.
        recent: How many bytes of its standard error are kept.
    """

    client: ClassVar[schema.Implementation] = schema.Implementation(name="ostro", version="0")
    largest: ClassVar[int] = 2**26
    recent: ClassVar[int] = 4_000

    def __init__(
        self,
        command: Sequence[str],
        *,
        root: Path,
        hear: Callable[[str, Any], None],
        notice: Callable[[str, dict[str, Any]], None] | None = None,
        env: Mapping[str, str] | None = None,
        toolsets: Sequence[Toolset] = (),
    ) -> None:
        """Describe the program, without starting it.

        Args:
            command: The program and its arguments.
            root: The folder it runs and works in.
            hear: Called with each update the program sends, in order: the session's id, and one
                of the ``acp.schema`` updates. What a prompt sent is all heard before ``prompt``
                returns.
            notice: Called with each notice that only this program sends, one not in the
                protocol: its method, with no leading underscore, and its params.
            env: Variables added to this process's environment for the program.
            toolsets: The tools it is given.
        """
        self.command, self.root = command, root.resolve()
        self.hear, self.notice = hear, notice
        self.env = {**os.environ, **(env or {})}
        self.toolsets = {toolset.name: toolset for toolset in toolsets}
        self.name = Path(command[0]).name
        self.running = AsyncExitStack()
        self.program: Any = None
        self.logged = b""

    async def __aenter__(self) -> Self:
        """Start the program and agree on the protocol.

        Raises:
            ACPError: It could not be started, speaks another version, or cannot take tools over
                the connection when it is given some.
        """
        logging.getLogger("acp.connection").addFilter(self.known)
        spawned = acp.spawn_agent_process(
            self,  # type: ignore[arg-type]
            *self.command,
            env=self.env,
            cwd=self.root,
            use_unstable_protocol=True,
            transport_kwargs={"limit": self.largest, "stderr": asyncio.subprocess.PIPE},
        )
        try:
            self.program, process = await self.running.enter_async_context(spawned)
        except OSError as error:
            raise ACPError(f"{self.name} could not be started: {error}") from error
        self.logging = asyncio.create_task(self.log(process.stderr))
        try:
            opened = await self.answered("initialize", self.program.initialize(
                protocol_version=acp.PROTOCOL_VERSION, client_info=self.client,
            ))
            if opened.protocol_version != acp.PROTOCOL_VERSION:
                raise ACPError(f"{self.name} speaks version {opened.protocol_version} of ACP")
            if self.toolsets and not opened.agent_capabilities.mcp_capabilities.acp:
                raise ACPError(f"{self.name} takes no tools over its ACP connection")
        except BaseException:
            await self.running.aclose()
            raise
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the program's input, and stop it if it does not end by itself."""
        await self.running.aclose()

    async def log(self, errors: asyncio.StreamReader) -> None:
        """Read the program's standard error to its end, and keep the latest of it."""
        while said := await errors.read(2**16):
            self.logged = (self.logged + said)[-self.recent :]

    async def new(self, **meta: Any) -> str:
        """Start a session, and return its id.

        Args:
            **meta: What only this program understands, sent as the request's ``_meta``.
        """
        asked = self.program.new_session(**self.place, **meta)
        return (await self.answered("session/new", asked)).session_id

    async def resume(self, session: str, **meta: Any) -> None:
        """Go on with a session the program saved, without hearing its messages again.

        Raises:
            ACPError: The program does not have it.
        """
        asked = self.program.resume_session(session_id=session, **self.place, **meta)
        await self.answered("session/resume", asked)

    async def mode(self, session: str, mode: str) -> None:
        """Set the mode a session works in, one of the program's own by its id.

        Raises:
            ACPError: The program has no such mode.
        """
        asked = self.program.set_session_mode(session_id=session, mode_id=mode)
        await self.answered("session/set_mode", asked)

    async def prompt(self, session: str, said: Sequence[Text | File]) -> str:
        """Prompt a session, and return why the program stopped once it has.

        Returns:
            An ACP stop reason, such as ``end_turn``, or ``cancelled`` after ``cancel``.

        Raises:
            ACPError: The program failed, or ended before it was done.
        """
        blocks = [Toolset.block(part) for part in said]
        asked = self.program.prompt(session_id=session, prompt=blocks)
        return (await self.answered("session/prompt", asked)).stop_reason

    async def request(self, method: str, **params: Any) -> dict[str, Any]:
        """Send a request that only this program takes, and return its answer.

        Args:
            method: The request's method, with no leading underscore.
            **params: Its params.

        Raises:
            ACPError: The program refused it, or does not know it.
        """
        return await self.answered(method, self.program.ext_method(method, params))

    async def cancel(self, session: str) -> None:
        """Ask the program to stop what a prompt has it doing. That ``prompt`` then returns."""
        await self.answered("session/cancel", self.program.cancel(session_id=session))

    @property
    def place(self) -> dict[str, Any]:
        """Where every session works, and the tools it is given."""
        servers = [schema.AcpMcpServer(name=name, server_id=name) for name in self.toolsets]
        return {"cwd": str(self.root), "mcp_servers": servers}

    async def answered[R](self, method: str, answer: Awaitable[R]) -> R:
        """Return the program's answer to a request.

        Raises:
            ACPError: It answered with an error, or its output ended first.
        """
        try:
            return await answer
        except acp.RequestError as error:
            detail = f" ({error.data})" if error.data else ""
            raise ACPError(
                f"{self.name} failed {method}: {error}{detail}",
                context={"method": method, "code": error.code},
            ) from error
        except ConnectionError as error:
            await asyncio.wait([self.logging], timeout=1)
            raise ACPError(
                f"{self.name} ended before it answered {method}",
                context={"method": method, "logged": self.logged.decode(errors="replace")},
            ) from error

    async def session_update(self, session_id: str, update: Any, **_: Any) -> None:
        """Pass on what the program says it is doing."""
        self.hear(session_id, update)

    @staticmethod
    def known(record: logging.LogRecord) -> bool:
        """Keep a notice that Ostro has no use for out of the log, where ACP reports an error."""
        error = record.exc_info[1] if record.exc_info else None
        unknown = acp.RequestError.method_not_found("").code
        return not (isinstance(error, acp.RequestError) and error.code == unknown)

    async def ext_notification(self, method: str, params: dict[str, Any]) -> None:
        """Pass on a notice only this program sends."""
        if self.notice is not None:
            self.notice(method, params)

    async def request_permission(
        self, options: list[schema.PermissionOption], **_: Any,
    ) -> schema.RequestPermissionResponse:
        """Refuse this once, where the program offers that, and otherwise call the question off."""
        refusal = next((option for option in options if option.kind == "reject_once"), None)
        outcome = (
            schema.AllowedOutcome(outcome="selected", option_id=refusal.option_id)
            if refusal
            else schema.DeniedOutcome(outcome="cancelled")
        )
        return schema.RequestPermissionResponse(outcome=outcome)

    async def mcp_message(
        self,
        server_id: str,
        request_id: str,
        method: str,
        params: dict[str, Any] | None = None,
        tool_call_id: str | None = None,
        **_: Any,
    ) -> dict[str, Any]:
        """Answer a program that lists or calls the tools it was given."""
        toolset = self.toolsets.get(server_id)
        if toolset is None:
            return {"error": {"code": -32602, "message": f"No server is named {server_id}"}}
        return await toolset.answer(method, params or {}, tool_call_id or request_id)
