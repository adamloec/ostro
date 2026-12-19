"""The agent loop — ask the model, run the tools it calls, repeat until it answers."""

import asyncio
from dataclasses import dataclass

from ostro.kernel import BasePlugin, Context, NoConfig, Signal
from ostro.lib.exceptions import ProviderError
from ostro.messages import Chunk, Message, Role, StopReason, ToolCall
from ostro.providers import Effort, Prompt, ProviderFor
from ostro.tools import ListTools, RunTool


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
