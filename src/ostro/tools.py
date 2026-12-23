"""Tools — functions a model can call, and the calls that list and run them.

``@tool`` makes a tool of a function, async or plain. A plugin offers tools by wrapping
``ListTools``; an agent runs each tool call through ``RunTool``, which wrappers can watch,
approve, refuse or trim. A result too long for the model is cut, and can be kept whole behind a
handle that ``read_result`` reads on from.
"""

import asyncio
import inspect
import json
import sys
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from functools import cached_property, lru_cache, partial
from typing import TYPE_CHECKING, Any, overload

from pydantic import BaseModel, ConfigDict, Field, create_model
from pydantic_core import to_jsonable_python

from ostro.kernel import Call, Listing
from ostro.lib.schema import PromptSchema
from ostro.messages import Content, Message, Text, ToolCall, ToolResult
from ostro.providers import ToolSpec
from ostro.stores import BaseStore

if TYPE_CHECKING:
    from ostro.agent import Run

type ToolFunction = Callable[..., Awaitable[Content | Result]]
"""An async function a tool calls: it returns text, text and files, or either with data."""

type BlockingFunction = Callable[..., Content | Result]
"""A plain function ``@tool`` makes a tool of, run in a thread: it returns what an async one may."""


@dataclass(frozen=True)
class Result:
    """What a tool returns when the application needs more of it than the model does.

    Attributes:
        content: What the model reads: text, or text and files.
        data: What the application gets beside it, on the ``ToolResult`` the run yields and its
            session keeps: anything JSON can hold, pydantic models and dates among it. No model
            is sent it, so it costs no tokens.
    """

    content: Content
    data: Any = None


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
            step on a worker, and does not cut its result. Outside a durable run it changes
            nothing.
        result_chars: The most text, in characters, one of its results gives the model, in
            place of its agent's ``result_chars``. None takes the agent's.
        runs_alone: Whether each of its calls waits for those before it in the reply to finish,
            and holds up those after it, as one that changes what others read must.
        takes_self: Whether ``function`` is a method still without its object, as on the class.
            Read from an object, as ``shop.order_status``, the tool holds that object.

    Raises:
        TypeError: Its ``spec`` was asked for while it is a method without its object.
    """

    name: str
    description: str
    parameters: type[BaseModel] | dict[str, Any]
    function: ToolFunction
    takes_deps: bool = False
    timeout_seconds: float | None = None
    reads_only: bool = False
    orchestrates: bool = False
    result_chars: int | None = None
    runs_alone: bool = False
    takes_self: bool = False

    def __get__(self, instance: object | None, owner: type | None = None) -> Tool:
        """Return the tool holding the object it is read from, when it is a method.

        The tool of every object shares the parameters made once with the class, so a new
        object for each run costs next to nothing.
        """
        if instance is None or not self.takes_self:
            return self
        return replace(self, function=partial(self.function, instance), takes_self=False)

    @cached_property
    def spec(self) -> ToolSpec:
        """The tool as a model sees it, with its marks, made once."""
        if self.takes_self:
            raise TypeError(f"{self.name} is a method: give the tool of an object, not its class's")
        parameters = self.parameters
        schema = parameters if isinstance(parameters, dict) else PromptSchema.of(parameters)
        return ToolSpec(
            name=self.name,
            description=self.description,
            parameters=schema,
            reads_only=self.reads_only,
            runs_alone=self.runs_alone,
        )

    @staticmethod
    @lru_cache(maxsize=1024)
    def of(
        function: ToolFunction | BlockingFunction,
        timeout_seconds: float | None,
        reads_only: bool = False,
        orchestrates: bool = False,
        result_chars: int | None = None,
        runs_alone: bool = False,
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
            if name not in ("self", "deps")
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
            result_chars,
            runs_alone,
            "self" in signature,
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
                returned = await self.function(**keywords)
            result = returned if isinstance(returned, Result) else Result(returned)
            data = to_jsonable_python(result.data)
        except TimeoutError:
            failure = Text(text=f"The tool ran past {self.timeout_seconds} seconds and was stopped")
            return ToolResult(call_id=call.id, content=[failure], is_error=True)
        except Exception as error:
            failure = Text(text=f"{type(error).__name__}: {error}")
            return ToolResult(call_id=call.id, content=[failure], is_error=True)
        return ToolResult(call_id=call.id, content=Message.parted(result.content), data=data)


@overload
def tool(
    function: ToolFunction | BlockingFunction,
    /,
    *,
    timeout_seconds: float | None = None,
    reads_only: bool = False,
    orchestrates: bool = False,
    result_chars: int | None = None,
    runs_alone: bool = False,
) -> Tool: ...


@overload
def tool(
    *,
    timeout_seconds: float | None = None,
    reads_only: bool = False,
    orchestrates: bool = False,
    result_chars: int | None = None,
    runs_alone: bool = False,
) -> Callable[[ToolFunction | BlockingFunction], Tool]: ...


def tool(
    function: ToolFunction | BlockingFunction | None = None,
    /,
    *,
    timeout_seconds: float | None = None,
    reads_only: bool = False,
    orchestrates: bool = False,
    result_chars: int | None = None,
    runs_alone: bool = False,
) -> Tool | Callable[[ToolFunction | BlockingFunction], Tool]:
    """Make a tool of a function, used as ``@tool`` or ``@tool(timeout_seconds=30)``.

    The function's name names the tool and its docstring describes it to the model. Its
    parameters are the tool's arguments, validated by their annotations, with their defaults. To
    describe one, annotate it as ``Annotated[str, Field(description=...)]``. A parameter named
    ``deps`` is not an argument: it receives the dependencies the run was given.

    A method becomes a tool of each object of its class, which holds what the tool needs, such
    as a database and the signed-in user: ``tools=[Shop(database, user).order_status]``.

    It returns text for the model to read, text and files, or a ``Result``, which holds data for
    the application besides.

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
        result_chars: The most text, in characters, one of its results gives the model, in
            place of its agent's ``result_chars``, such as more for a tool whose results are
            read whole.
        runs_alone: Whether each call waits for those before it in the reply to finish, and holds
            up those after it, such as for a tool that changes what others read. The calls of a
            reply run together otherwise.
    """
    if function is None:
        return lambda decorated: tool(
            decorated,
            timeout_seconds=timeout_seconds,
            reads_only=reads_only,
            orchestrates=orchestrates,
            result_chars=result_chars,
            runs_alone=runs_alone,
        )
    return Tool.of(
        function, timeout_seconds, reads_only, orchestrates, result_chars, runs_alone,
    )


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
        """The core of the call: run the tool with its agent, or report an unknown one."""
        if event.tool is None:
            missing = Text(text=f"No tool is named {event.call.name}")
            return ToolResult(call_id=event.call.id, content=[missing], is_error=True)
        return await event.run.agent.use(event.tool, event.call, event.run.deps)


class KeptResult(BaseModel):
    """A tool result too long for the model, kept whole: where ``read_result`` reads on from."""

    handle: str = Field(description="The handle the cut result gave.")
    offset: int = Field(default=0, ge=0, description="The character to read on from.")

    @staticmethod
    async def cut(result: ToolResult, limit: int, store: BaseStore | None) -> ToolResult:
        """Return ``result`` with its text cut to its first ``limit`` characters, and a note.

        Files the result holds stay. Given a store, the whole text is kept there as a session of
        its own, named by a handle, and the note says how to read on. Otherwise it only says how
        much was cut.
        """
        text = "\n".join(part.text for part in result.content if isinstance(part, Text))
        if len(text) <= limit:
            return result
        reading = ""
        if store is not None:
            handle = f"result-{uuid.uuid4().hex}"
            await store.keep_text(handle, text)
            reading = f" Read on with read_result, handle {handle}, offset {limit}."
        files = [part for part in result.content if not isinstance(part, Text)]
        note = f"[Cut to the first {limit} of {len(text)} characters.{reading}]"
        cut = Text(text=f"{text[:limit]}\n\n{note}")
        return result.model_copy(update={"content": [cut, *files]})

    @staticmethod
    def tool(store: BaseStore, chars: int) -> Tool:
        """Return the ``read_result`` tool, which reads kept results from ``store``.

        It reads ``chars`` characters at a time, and its pages are never cut again.
        """
        description = "Read on in a tool result that was cut, from the handle it gave."
        reading = partial(KeptResult.read, store, chars)
        return Tool(
            "read_result",
            description,
            KeptResult,
            reading,
            reads_only=True,
            result_chars=sys.maxsize,
        )

    @staticmethod
    async def read(store: BaseStore, chars: int, handle: str, offset: int = 0) -> str:
        """Return ``chars`` characters of the result kept as ``handle``, from ``offset``.

        Raises:
            ValueError: No result is kept under the handle.
        """
        text = await store.read_text(handle)
        end = min(offset + chars, len(text))
        if end >= len(text):
            return text[offset:]
        note = f"[Characters {offset} to {end} of {len(text)}. Read on from offset {end}.]"
        return f"{text[offset:end]}\n\n{note}"
