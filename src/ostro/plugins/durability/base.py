"""The base of every durability plugin: what a durable run asks of its engine."""

from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, AsyncIterator
from typing import TYPE_CHECKING, Any

from ostro.kernel import BasePlugin, Context
from ostro.messages import Chunk, Message, ToolResult
from ostro.providers import ToolSpec
from ostro.tools import Tool

if TYPE_CHECKING:
    from ostro.agent import KeepMessages, Run, StreamReply
    from ostro.tools import RunTool


class BaseDurability(BasePlugin, ABC):
    """Base for a plugin that makes a kernel's runs durable on an engine, such as Temporal.

    It provides itself as the ``BaseDurability`` service, so an engine lists ``BaseDurability``
    in ``provides``. A run that finds one does all its I/O through it, as durable steps the
    engine runs on its workers and keeps the results of: each model reply and tool call, the
    agent's tool list, MCP servers' included, and the session's loading and keeping. Wrappers on
    ``StreamReply``, ``RunTool`` and ``KeepMessages`` still run around each step, in the run,
    whatever order the plugins loaded in. The rest of the run is the engine's workflow code,
    which does no I/O. An engine that rebuilds a run by replaying it says when it is, and gives
    the time from its own clock, so a plugin that measures the run counts each step once. A tool
    that orchestrates, whose function only starts durable work, runs in the workflow code itself.
    """

    async def apply(self, ctx: Context) -> None:
        """Provide this plugin as the kernel's durability."""
        ctx.provide(BaseDurability, self)

    @abstractmethod
    async def reply(self, event: StreamReply) -> Message:
        """Return the model's whole reply to ``event``'s prompt, from a durable step."""

    @abstractmethod
    async def execute(self, event: RunTool) -> ToolResult:
        """Return the result of ``event``'s tool call, from a durable step.

        A call to one nobody offers runs here with ``RunTool.execute`` instead, and a call to a
        tool that orchestrates runs here with the tool, uncut.
        """

    @abstractmethod
    async def specs(self, run: Run[Any]) -> list[ToolSpec]:
        """Return the agent's own tools as the model sees them, from a durable step."""

    @abstractmethod
    async def load(self, run: Run[Any]) -> list[Message]:
        """Return what the agent's store holds for the run's session, from a durable step."""

    @abstractmethod
    async def append(self, event: KeepMessages) -> None:
        """Keep ``event``'s messages in the agent's store for its session, in a durable step."""

    @property
    @abstractmethod
    def replaying(self) -> bool:
        """Whether the engine is replaying the run: what happens now already happened once."""

    @abstractmethod
    def now(self) -> float:
        """Return the time in seconds on the engine's clock, which reads the same on a replay."""

    async def hand_off(self, run: Run[Any]) -> None:
        """Hand the run off before its next reply, when the engine would have it go on afresh.

        A run handed off ends here, and goes on from its session in a run with no prompt. By
        default no run is handed off.
        """

    async def toolbox(self, run: Run[Any]) -> list[Tool]:
        """Return the agent's own tools for a durable run, each to be run on a worker.

        Each holds only what the model sees: a call to it is a durable step, which finds the tool
        again on a worker, so it never runs here. A tool that orchestrates is the agent's own
        instead, to run here.
        """
        orchestrating = {
            entry.name: entry
            for entry in run.agent.tools
            if isinstance(entry, Tool) and entry.orchestrates
        }
        return [
            orchestrating.get(spec.name)
            or Tool(
                spec.name,
                spec.description,
                spec.parameters,
                BaseDurability.elsewhere,
                reads_only=spec.reads_only,
            )
            for spec in await self.specs(run)
        ]

    @staticmethod
    async def elsewhere(**arguments: Any) -> str:
        """Stand in for a tool that runs on a worker.

        Raises:
            RuntimeError: Always: a durable run calls its tools as durable steps.
        """
        raise RuntimeError("This tool runs on a worker, as a durable step")

    async def stream(self, event: StreamReply) -> AsyncIterator[Chunk]:
        """The core of ``StreamReply`` in a durable run: the reply, each part in one chunk."""
        return BaseDurability.replay((await self.reply(event)).chunks())

    @staticmethod
    async def replay(chunks: list[Chunk]) -> AsyncGenerator[Chunk]:
        """Yield ``chunks`` in order."""
        for chunk in chunks:
            yield chunk
