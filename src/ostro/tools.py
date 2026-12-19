"""Tools — functions a model can call, and the calls that list and run them.

``@tool`` makes a tool of an async function. A plugin offers tools by wrapping ``ListTools``;
an agent runs each tool call through ``RunTool``, which wrappers can watch, approve, refuse or
trim.
"""

import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

from pydantic import BaseModel, ValidationError, create_model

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
        function: Called with the validated arguments as keywords; returns text, or text and
            file parts.
        takes_deps: Whether ``function`` also takes the run's dependencies, as ``deps``.
    """

    name: str
    description: str
    parameters: type[BaseModel]
    function: Callable[..., Awaitable[str | list[Text | File]]]
    takes_deps: bool = False

    def spec(self) -> ToolSpec:
        """Return the tool as a model sees it."""
        return ToolSpec(
            name=self.name,
            description=self.description,
            parameters=self.parameters.model_json_schema(),
        )

    async def run(self, call: ToolCall, deps: Any = None) -> ToolResult:
        """Run the tool for one call.

        Arguments that do not validate, and an exception the function raises, come back as an
        error result the model can read, rather than raising.

        Args:
            call: The model's call.
            deps: The run's dependencies, passed on when the function takes them.
        """
        try:
            arguments = self.parameters.model_validate_json(call.arguments or "{}")
        except ValidationError as error:
            failure = Text(text=f"The arguments are invalid: {error}")
            return ToolResult(call_id=call.id, content=[failure], is_error=True)
        try:
            keywords = {**dict(arguments), **({"deps": deps} if self.takes_deps else {})}
            output = await self.function(**keywords)
        except Exception as error:
            failure = Text(text=f"{type(error).__name__}: {error}")
            return ToolResult(call_id=call.id, content=[failure], is_error=True)
        content: list[Text | File] = [Text(text=output)] if isinstance(output, str) else output
        return ToolResult(call_id=call.id, content=content)


def tool(function: Callable[..., Awaitable[str | list[Text | File]]]) -> Tool:
    """Make a tool of an async function, used as a decorator: ``@tool``.

    The function's name names the tool and its docstring describes it to the model. Its
    parameters are the tool's arguments, validated by their annotations, with their defaults. To
    describe one, annotate it as ``Annotated[str, Field(description=...)]``. A parameter named
    ``deps`` is not an argument: it receives the dependencies the run was given.
    """
    signature = inspect.signature(function).parameters
    fields: dict[str, Any] = {
        name: (
            Any if parameter.annotation is parameter.empty else parameter.annotation,
            ... if parameter.default is parameter.empty else parameter.default,
        )
        for name, parameter in signature.items()
        if name != "deps"
    }
    parameters = create_model(function.__name__, **fields)
    description = inspect.getdoc(function) or ""
    return Tool(function.__name__, description, parameters, function, "deps" in signature)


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
        deps: The run's dependencies, such as who it runs for.
    """

    call: ToolCall
    tool: Tool | None
    deps: Any = None

    @staticmethod
    async def execute(event: RunTool) -> ToolResult:
        """The core of the call: run the tool, or report that the model named an unknown one."""
        if event.tool is None:
            missing = Text(text=f"No tool is named {event.call.name}")
            return ToolResult(call_id=event.call.id, content=[missing], is_error=True)
        return await event.tool.run(event.call, event.deps)
