"""The base of every durability plugin: what a durable run asks of its engine."""

from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, AsyncIterator
from typing import TYPE_CHECKING

from pydantic import BaseModel

from ostro.kernel import BasePlugin, Context
from ostro.messages import Chunk, Message, ToolResult

if TYPE_CHECKING:
    from ostro.agent import StreamReply
    from ostro.tools import RunTool


class BaseDurability[C: BaseModel](BasePlugin[C], ABC):
    """Base for a plugin that makes a kernel's runs durable on an engine, such as Temporal.

    It provides itself as the ``BaseDurability`` service, so an engine lists ``BaseDurability``
    in ``provides``. A run that finds one has it run each model reply and each tool call as a
    durable step: the engine runs the step on its workers and keeps the result. Wrappers on
    ``StreamReply`` and ``RunTool`` still run around each step, in the run, whatever order the
    plugins loaded in. The rest of the run is then the engine's workflow code, so it must not do
    I/O of its own: MCP servers and stores are not durable yet.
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

    async def stream(self, event: StreamReply) -> AsyncIterator[Chunk]:
        """The core of ``StreamReply`` in a durable run: the reply, each part in one chunk."""
        return BaseDurability.replay((await self.reply(event)).chunks())

    @staticmethod
    async def replay(chunks: list[Chunk]) -> AsyncGenerator[Chunk]:
        """Yield ``chunks`` in order."""
        for chunk in chunks:
            yield chunk
