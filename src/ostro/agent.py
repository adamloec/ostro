"""Agent — a model with its instructions, and the loop that runs it until it answers."""

import asyncio
from dataclasses import dataclass

from pydantic import BaseModel, Field

from ostro.kernel import Context, Signal
from ostro.lib.exceptions import ProviderError
from ostro.messages import Chunk, Message, Role, StopReason, Text, ToolCall
from ostro.providers import Effort, Prompt, ProviderFor
from ostro.tools import ListTools, RunTool


@dataclass(frozen=True)
class Streamed(Signal):
    """A chunk of the reply the model is writing. Listen in a run's scope to show it live."""

    chunk: Chunk


class Agent(BaseModel):
    """An agent: a model, its instructions, and the loop that runs it.

    It keeps no state between runs. The context a run is given decides which provider, tools and
    listeners it reaches, so a scope opened for a run keeps it apart from every other run. For a
    different loop, subclass it and override ``run``.
    """

    model: str = Field(description="The provider and the model, such as anthropic:claude-opus-5-5.")
    instructions: str = Field(
        default="", description="The system prompt, sent ahead of the transcript when set.",
    )
    effort: Effort | None = Field(default=None, description="How hard the model works.")
    max_turns: int = Field(
        default=50,
        description="The most replies one run asks for. A run ends there even while the model "
        "is still calling tools.",
    )
    tools: list[str] = Field(
        default_factory=list,
        description="The names of the offered tools it may use. Empty allows every one.",
    )

    async def run(self, ctx: Context, messages: list[Message]) -> list[Message]:
        """Run the agent from ``messages`` until the model stops calling tools.

        Each reply streams through ``Streamed`` signals. The tool calls of one reply run
        together, and their results go back as one message. A call to a tool the agent may not
        use comes back as an error, as for a tool nobody offers.

        Args:
            ctx: The run's context, usually a scope opened for it.
            messages: The transcript so far. It is not changed.

        Returns:
            The messages the run added: each reply, and after a reply that called tools, the
            message with their results.

        Raises:
            ProviderError: No provider is loaded for the model, or the provider failed.
        """
        name, _, model_id = self.model.partition(":")
        provider = await ctx.ask(ProviderFor(name=name)) if model_id else None
        if provider is None:
            raise ProviderError(
                f"No provider is loaded for {self.model!r}; name a model as provider:model, "
                "such as anthropic:claude-opus-5-5",
                context={"model": self.model},
            )
        offered = await ctx.call(ListTools(), ListTools.nothing)
        tools = {tool.name: tool for tool in offered if not self.tools or tool.name in self.tools}
        specs = [tool.spec() for tool in tools.values()]
        instructions = Message(role=Role.SYSTEM, parts=[Text(text=self.instructions)])
        lead = [instructions] if self.instructions else []
        added: list[Message] = []
        for _ in range(self.max_turns):
            transcript = [*lead, *messages, *added]
            prompt = Prompt(model=model_id, messages=transcript, tools=specs, effort=self.effort)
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
