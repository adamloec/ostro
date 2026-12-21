"""Tools — functions a model can call, and the calls that list and run them.

``@tool`` makes a tool of a function, async or plain. A plugin offers tools by wrapping
``ListTools``; an agent runs each tool call through ``RunTool``, which wrappers can watch,
approve, refuse or trim.
"""

import asyncio
import inspect
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import cached_property, lru_cache, partial
from typing import TYPE_CHECKING, Any, overload

from pydantic import BaseModel, ConfigDict, create_model

from ostro.kernel import Call, Listing
from ostro.lib.schema import PromptSchema
from ostro.messages import File, Text, ToolCall, ToolResult
from ostro.providers import ToolSpec

if TYPE_CHECKING:
    from ostro.agent import Run

type ToolFunction = Callable[..., Awaitable[str | list[Text | File]]]
"""An async function a tool calls: it returns text, or text and file parts."""

type BlockingFunction = Callable[..., str | list[Text | File]]
"""A plain function ``@tool`` makes a tool of, run in a thread: it returns text, or parts."""


@dataclass(frozen=True)
class Tool:
    """A function a model can call.

    Attributes:
        name: The name the model calls it by.
        description: What it does, for the model.
        parameters: The pydantic model its arguments validate against, or the JSON schema of
            arguments passed on unchecked, for a tool another process checks, such as an MCP
            server's.
        function: Called with the validated arguments as keywords.
        takes_deps: Whether ``function`` also takes the run's dependencies, as ``deps``.
        timeout_seconds: How long one call may run before it is stopped. None lets it run.
        reads_only: Whether it only reads, changing nothing, so ``Approvals`` runs it in any
            mode.
        orchestrates: Whether its function only starts durable work, such as a Temporal child
            workflow, so a durable run calls it in the workflow code itself rather than as a
            step on a worker. Outside a durable run it changes nothing.
    """

    name: str
    description: str
    parameters: type[BaseModel] | dict[str, Any]
    function: ToolFunction
    takes_deps: bool = False
    timeout_seconds: float | None = None
    reads_only: bool = False
    orchestrates: bool = False

    @cached_property
    def spec(self) -> ToolSpec:
        """The tool as a model sees it, and whether it only reads, made once."""
        parameters = self.parameters
        schema = parameters if isinstance(parameters, dict) else PromptSchema.of(parameters)
        return ToolSpec(
            name=self.name,
            description=self.description,
            parameters=schema,
            reads_only=self.reads_only,
        )

    @staticmethod
    @lru_cache(maxsize=1024)
    def of(
        function: ToolFunction | BlockingFunction,
        timeout_seconds: float | None,
        reads_only: bool = False,
        orchestrates: bool = False,
    ) -> Tool:
        """Return the tool of ``function``, made the first time it is asked for, as ``tool`` says.

        A tool follows from its function's signature and docstring alone, and making one builds
        a pydantic model for its parameters, so the same function, timeout and markings give the
        same tool. The 1,024 asked for most recently are kept.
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
        parameters = create_model(
            function.__name__, __config__=ConfigDict(extra="forbid"), **fields,
        )
        description = inspect.getdoc(function) or ""
        calls = (
            function
            if inspect.iscoroutinefunction(function)
            else partial(asyncio.to_thread, function)
        )
        return Tool(
            function.__name__,
            description,
            parameters,
            calls,
            "deps" in signature,
            timeout_seconds,
            reads_only,
            orchestrates,
        )

    def arguments(self, raw: str) -> dict[str, Any]:
        """Return a call's JSON arguments as keywords for the function.

        Raises:
            ValueError: The arguments are not a JSON object, or do not validate.
        """
        if not isinstance(self.parameters, dict):
            return dict(self.parameters.model_validate_json(raw or "{}"))
        given = json.loads(raw or "{}")
        if not isinstance(given, dict):
            raise ValueError("The arguments are not a JSON object")
        return given

    async def run(self, call: ToolCall, deps: Any = None) -> ToolResult:
        """Run the tool for one call.

        Arguments that do not validate, a call that runs past ``timeout_seconds``, and an
        exception the function raises come back as an error result the model can read, rather
        than raising.

        Args:
            call: The model's call.
            deps: The run's dependencies, passed on when the function takes them.
        """
        try:
            arguments = self.arguments(call.arguments)
        except ValueError as error:
            failure = Text(text=f"The arguments are invalid: {error}")
            return ToolResult(call_id=call.id, content=[failure], is_error=True)
        keywords = {**arguments, **({"deps": deps} if self.takes_deps else {})}
        try:
            async with asyncio.timeout(self.timeout_seconds):
                output = await self.function(**keywords)
        except TimeoutError:
            failure = Text(text=f"The tool ran past {self.timeout_seconds} seconds and was stopped")
            return ToolResult(call_id=call.id, content=[failure], is_error=True)
        except Exception as error:
            failure = Text(text=f"{type(error).__name__}: {error}")
            return ToolResult(call_id=call.id, content=[failure], is_error=True)
        content: list[Text | File] = [Text(text=output)] if isinstance(output, str) else output
        return ToolResult(call_id=call.id, content=content)


@overload
def tool(
    function: ToolFunction | BlockingFunction,
    /,
    *,
    timeout_seconds: float | None = None,
    reads_only: bool = False,
    orchestrates: bool = False,
) -> Tool: ...


@overload
def tool(
    *, timeout_seconds: float | None = None, reads_only: bool = False, orchestrates: bool = False,
) -> Callable[[ToolFunction | BlockingFunction], Tool]: ...


def tool(
    function: ToolFunction | BlockingFunction | None = None,
    /,
    *,
    timeout_seconds: float | None = None,
    reads_only: bool = False,
    orchestrates: bool = False,
) -> Tool | Callable[[ToolFunction | BlockingFunction], Tool]:
    """Make a tool of a function, used as ``@tool`` or ``@tool(timeout_seconds=30)``.

    The function's name names the tool and its docstring describes it to the model. Its
    parameters are the tool's arguments, validated by their annotations, with their defaults. To
    describe one, annotate it as ``Annotated[str, Field(description=...)]``. A parameter named
    ``deps`` is not an argument: it receives the dependencies the run was given.

    An async function runs on the event loop. A plain one runs in a thread, so a call that
    blocks, such as a database driver's, holds up nothing else. A thread cannot be stopped: a
    plain function past its timeout runs on until it returns, and what it returns is dropped.
    A function is made into a tool once: asking again gives the same tool.

    Args:
        function: The function, when used bare as ``@tool``.
        timeout_seconds: How long one call may run before it is stopped. None lets it run.
        reads_only: Whether the function only reads, changing nothing. ``Approvals`` runs such
            a tool in every mode.
        orchestrates: Whether the function only starts durable work, such as a Temporal child
            workflow, so a durable run calls it in the workflow code itself. It must be the
            workflow's agent's own tool.
    """
    if function is None:
        return lambda decorated: tool(
            decorated,
            timeout_seconds=timeout_seconds,
            reads_only=reads_only,
            orchestrates=orchestrates,
        )
    return Tool.of(function, timeout_seconds, reads_only, orchestrates)


@dataclass(frozen=True)
class ListTools(Listing[Tool]):
    """Asks for every tool a run may use: a plugin offers its tools by wrapping it."""


@dataclass(frozen=True)
class RunTool(Call[ToolResult]):
    """Runs one tool call. Wrappers can watch it, approve or refuse it, or trim what it returns.

    Attributes:
        call: The model's call.
        tool: The offered tool it names, or None when no tool has that name.
        run: The run the call belongs to: its dependencies, such as who it runs for, and what
            it has added so far, the reply holding this call included.
    """

    call: ToolCall
    tool: Tool | None
    run: Run[Any]

    @staticmethod
    async def execute(event: RunTool) -> ToolResult:
        """The core of the call: run the tool, or report that the model named an unknown one."""
        if event.tool is None:
            missing = Text(text=f"No tool is named {event.call.name}")
            return ToolResult(call_id=event.call.id, content=[missing], is_error=True)
        return await event.tool.run(event.call, event.run.deps)
