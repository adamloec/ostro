"""Tools — functions a model can call, and the calls that list and run them.

A plugin offers tools by wrapping ``ListTools``; the loop runs each tool call through
``RunTool``, which wrappers can watch, approve, refuse or trim.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

from pydantic import BaseModel, ValidationError

from ostro.kernel import Call
from ostro.messages import File, Text, ToolCall, ToolResult
from ostro.providers import ToolSpec


@dataclass(frozen=True)
class Tool:
    """A function a model can call.

    Attributes:
        name: The name the model calls it by.
        description: What it does, for the model.
        parameters: The pydantic model its arguments validate against.
        function: Called with the validated arguments; returns text, or text and file parts.
    """

    name: str
    description: str
    parameters: type[BaseModel]
    function: Callable[[Any], Awaitable[str | list[Text | File]]]

    def spec(self) -> ToolSpec:
        """Return the tool as a model sees it."""
        return ToolSpec(
            name=self.name,
            description=self.description,
            parameters=self.parameters.model_json_schema(),
        )

    async def run(self, call: ToolCall) -> ToolResult:
        """Run the tool for one call.

        Arguments that do not validate, and an exception the function raises, come back as an
        error result the model can read, rather than raising.
        """
        try:
            arguments = self.parameters.model_validate_json(call.arguments or "{}")
        except ValidationError as error:
            failure = Text(text=f"The arguments are invalid: {error}")
            return ToolResult(call_id=call.id, content=[failure], is_error=True)
        try:
            output = await self.function(arguments)
        except Exception as error:
            failure = Text(text=f"{type(error).__name__}: {error}")
            return ToolResult(call_id=call.id, content=[failure], is_error=True)
        content: list[Text | File] = [Text(text=output)] if isinstance(output, str) else output
        return ToolResult(call_id=call.id, content=content)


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
