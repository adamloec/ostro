"""Agent events: the calls that list and run tools, and the signal a streamed reply sends."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import partial

from ostro.agent.tool import Tool
from ostro.kernel import Call, Signal
from ostro.messages import Chunk, Text, ToolCall, ToolResult


@dataclass(frozen=True)
class ListTools(Call[list[Tool]]):
    """Asks for every tool a run may use.

    A plugin offers its tools by wrapping the call: ``ctx.on(ListTools, ListTools.offering(t))``.
    A scope can offer tools to its own run alone.
    """

    @staticmethod
    def offering(
        *tools: Tool,
    ) -> Callable[[ListTools, Callable[[ListTools], Awaitable[list[Tool]]]], Awaitable[list[Tool]]]:
        """Return a wrapper that adds ``tools`` to the list."""
        return partial(ListTools.offer, tools)

    @staticmethod
    async def offer(
        tools: tuple[Tool, ...],
        event: ListTools,
        proceed: Callable[[ListTools], Awaitable[list[Tool]]],
    ) -> list[Tool]:
        """List ``tools`` ahead of what the rest of the chain lists.

        Tools then list in the order their wrappers run: kernel-wide first, then a run's own.
        """
        return [*tools, *await proceed(event)]

    @staticmethod
    async def nothing(event: ListTools) -> list[Tool]:
        """The core of the call: no tools until a plugin offers some."""
        return []


@dataclass(frozen=True)
class RunTool(Call[ToolResult]):
    """Runs one tool call. Wrappers can watch it, approve or refuse it, or trim what it returns.

    Attributes:
        call: The model's call.
        tool: The offered tool it names, or None when no tool has that name.
    """

    call: ToolCall
    tool: Tool | None

    @staticmethod
    async def execute(event: RunTool) -> ToolResult:
        """The core of the call: run the tool, or report that the model named an unknown one."""
        if event.tool is None:
            missing = Text(text=f"No tool is named {event.call.name}")
            return ToolResult(call_id=event.call.id, content=[missing], is_error=True)
        return await event.tool.run(event.call)


@dataclass(frozen=True)
class Streamed(Signal):
    """A chunk of the reply the model is writing. Listen in a run's scope to show it live."""

    chunk: Chunk
