"""The base of every durability plugin: what a durable run asks of its engine."""

from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, AsyncIterator
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from ostro.kernel import BasePlugin, Context
from ostro.messages import Chunk, Message, ToolResult
from ostro.providers import ToolSpec
from ostro.tools import Tool

if TYPE_CHECKING:
    from ostro.agent import Run, StreamReply
    from ostro.tools import RunTool


class BaseDurability[C: BaseModel](BasePlugin[C], ABC):
    """Base for a plugin that makes a kernel's runs durable on an engine, such as Temporal.

    It provides itself as the ``BaseDurability`` service, so an engine lists ``BaseDurability``
    in ``provides``. A run that finds one does all its I/O through it, as durable steps the
    engine runs on its workers and keeps the results of: each model reply and tool call, the
    agent's tool list, MCP servers' included, and the session's loading and keeping. Wrappers on
    ``StreamReply`` and ``RunTool`` still run around each step, in the run, whatever order the
    plugins loaded in. The rest of the run is the engine's workflow code, which does no I/O.
    """

    async def apply(self, ctx: Context, config: C) -> None:
        """Provide this plugin as the kernel's durability."""
        ctx.provide(BaseDurability, self)

    @abstractmethod
    async def reply(self, event: StreamReply) -> Message:
        """Return the model's whole reply to ``event``'s prompt, from a durable step."""

    @abstractmethod
    async def execute(self, event: RunTool) -> ToolResult:
        """Return the result of ``event``'s tool call, from a durable step."""

    @abstractmethod
    async def specs(self, run: Run[Any]) -> list[ToolSpec]:
        """Return the agent's own tools as the model sees them, from a durable step."""

    @abstractmethod
    async def load(self, run: Run[Any]) -> list[Message]:
        """Return what the agent's store holds for the run's session, from a durable step."""

    @abstractmethod
    async def append(self, run: Run[Any], messages: list[Message]) -> None:
        """Keep ``messages`` in the agent's store for the run's session, in a durable step."""

    async def toolbox(self, run: Run[Any]) -> list[Tool]:
        """Return the agent's own tools for a durable run, each to be run on a worker.

        Each holds only what the model sees: a call to it is a durable step, which finds the tool
        again on a worker, so it never runs here.
        """
        return [
            Tool(spec.name, spec.description, spec.parameters, BaseDurability.elsewhere)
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
