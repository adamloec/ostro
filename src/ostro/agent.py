"""Agent — tools a model can call, and the loop that runs them until the model answers.

A plugin offers tools by wrapping ``ListTools``; the loop runs each tool call through
``RunTool``, which wrappers can watch, approve, refuse or trim. ``Loop.run`` asks the model,
runs the tools it calls and repeats, streaming each reply as ``Streamed`` signals.
"""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

from pydantic import BaseModel, ValidationError

from ostro.kernel import BasePlugin, Call, Context, NoConfig, Signal
from ostro.lib.exceptions import ProviderError
from ostro.messages import Chunk, File, Message, Role, StopReason, Text, ToolCall, ToolResult
from ostro.providers import Effort, Prompt, ProviderFor, ToolSpec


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


@dataclass(frozen=True)
class Streamed(Signal):
    """A chunk of the reply the model is writing. Listen in a run's scope to show it live."""

    chunk: Chunk


class Loop:
    """Runs an agent: asks the model, runs the tools it calls, and repeats until it answers.

    It keeps no state. The context a run is given decides which provider, tools and listeners it
    reaches, so a scope opened for a run keeps it apart from every other run.
    """

    async def run(
        self,
        ctx: Context,
        messages: list[Message],
        *,
        model: str,
        effort: Effort | None = None,
        max_turns: int = 50,
    ) -> list[Message]:
        """Run the agent from ``messages`` until the model stops calling tools.

        Each reply streams through ``Streamed`` signals. The tool calls of one reply run
        together, and their results go back as one message.

        Args:
            ctx: The run's context, usually a scope opened for it.
            messages: The transcript so far. It is not changed.
            model: The provider and the model, such as ``anthropic:claude-opus-5-5``.
            effort: How hard the model works.
            max_turns: The most replies one run asks for. The run ends there even while the
                model is still calling tools.

        Returns:
            The messages the run added: each reply, and after a reply that called tools, the
            message with their results.

        Raises:
            ProviderError: No provider is loaded for the model, or the provider failed.
        """
        name, _, model_id = model.partition(":")
        provider = await ctx.ask(ProviderFor(name=name)) if model_id else None
        if provider is None:
            raise ProviderError(
                f"No provider is loaded for {model!r}; name a model as provider:model, "
                "such as anthropic:claude-opus-5-5",
                context={"model": model},
            )
        tools = {tool.name: tool for tool in await ctx.call(ListTools(), ListTools.nothing)}
        specs = [tool.spec() for tool in tools.values()]
        added: list[Message] = []
        for _ in range(max_turns):
            transcript = [*messages, *added]
            prompt = Prompt(model=model_id, messages=transcript, tools=specs, effort=effort)
            reply = Message(role=Role.ASSISTANT)
            async for chunk in provider.stream(prompt):
                reply.absorb(chunk)
                await ctx.emit(Streamed(chunk=chunk))
            added.append(reply)
            calls = [part for part in reply.parts if isinstance(part, ToolCall)]
            if reply.stop is not StopReason.TOOL_CALLS or not calls:
                break
            runs = [RunTool(call=call, tool=tools.get(call.name)) for call in calls]
            results = await asyncio.gather(*(ctx.call(run, RunTool.execute) for run in runs))
            added.append(Message(role=Role.USER, parts=list(results)))
        return added


class LoopPlugin(BasePlugin[NoConfig]):
    """Provides the ``Loop`` service. Swap in another loop by providing it instead."""

    provides = (Loop,)

    async def apply(self, ctx: Context, config: NoConfig) -> None:
        """Provide the loop."""
        ctx.provide(Loop, Loop())
