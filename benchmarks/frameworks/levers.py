"""Levers: Ostro with one thing it sends the model changed, each measured against plain Ostro.

Each lever is a hypothesis about what makes a model faster, cheaper or more accurate. Run with
``ostro`` beside it, its row in the report's paired table is its effect. A lever that changes
nothing for one vendor, such as Anthropic's thinking on OpenAI, measures the noise instead. A
lever that wins becomes Ostro's default, and leaves this file.
"""

from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import replace
from typing import Any, ClassVar

from benchmarks.frameworks.base import Model
from benchmarks.frameworks.ostro import Ostro
from ostro.agent import StreamReply
from ostro.kernel import BasePlugin, Context, NoConfig
from ostro.messages import Chunk, Message, Role, Text, ToolResult
from ostro.plugins.tools import ToolSearch
from ostro.plugins.tuning import AdaptiveEffort
from ostro.providers import Anthropic, BaseProvider, Effort, Prompt, Settings
from ostro.tools import RunTool


class Unthinking(Anthropic):
    """Anthropic with thinking turned off: no reasoning before the reply."""

    def body(self, prompt: Prompt) -> dict[str, Any]:
        """Return the request body, asking for no thinking."""
        return {**super().body(prompt), "thinking": {"type": "disabled"}}


class RetryHint(BasePlugin[NoConfig]):
    """Ends the text of a failed tool call's result with a nudge to fix the call and retry."""

    hint: ClassVar[str] = "Fix the arguments and call the tool again; do not ask the user."

    async def apply(self, ctx: Context, config: NoConfig) -> None:
        """Wrap every tool call."""
        ctx.on(RunTool, self.hinted)

    async def hinted(
        self, event: RunTool, proceed: Callable[[RunTool], Awaitable[ToolResult]],
    ) -> ToolResult:
        """Run the call, and add the hint to the text of a result that failed."""
        result = await proceed(event)
        if not result.is_error:
            return result
        said = "".join(part.text for part in result.content if isinstance(part, Text))
        return result.model_copy(update={"content": [Text(text=f"{said}\n\n{self.hint}")]})


class ParallelHint(BasePlugin[NoConfig]):
    """Tells the model, ahead of its instructions, to make independent calls together."""

    note: ClassVar[str] = (
        "When several tool calls do not depend on each other's results, make them all in the "
        "same reply."
    )

    async def apply(self, ctx: Context, config: NoConfig) -> None:
        """Wrap every reply."""
        ctx.on(StreamReply, self.hinted)

    async def hinted(
        self,
        event: StreamReply,
        proceed: Callable[[StreamReply], Awaitable[AsyncIterator[Chunk]]],
    ) -> AsyncIterator[Chunk]:
        """Ask for the reply with the note as the prompt's first system message."""
        note = Message(role=Role.SYSTEM, parts=[Text(text=self.note)])
        messages = [note, *event.prompt.messages]
        prompt = event.prompt.model_copy(update={"messages": messages})
        return await proceed(replace(event, prompt=prompt))


class LowEffort(Ostro):
    """Low effort on every reply."""

    name: ClassVar[str] = "ostro+effort-low"
    settings: ClassVar[Settings] = Settings(effort=Effort.LOW)


class Adaptive(Ostro):
    """Adaptive effort: high to plan, low after clean tool results, higher after a failure."""

    name: ClassVar[str] = "ostro+adaptive-effort"
    plugins: ClassVar[tuple[tuple[type[BasePlugin[Any]], Any], ...]] = ((AdaptiveEffort, None),)


class NoThinking(Ostro):
    """Anthropic's thinking turned off. On OpenAI, plain Ostro: it measures the noise."""

    name: ClassVar[str] = "ostro+no-thinking"

    def provider(self, model: Model) -> BaseProvider:
        """Return Anthropic without thinking, or OpenAI as it is."""
        if model.vendor == "anthropic":
            return Unthinking(model=model.name, api_key=model.api_key)
        return super().provider(model)


class Retrying(Ostro):
    """A failed tool call's result ends with a nudge to fix the call and retry."""

    name: ClassVar[str] = "ostro+retry-hint"
    plugins: ClassVar[tuple[tuple[type[BasePlugin[Any]], Any], ...]] = ((RetryHint, None),)


class Parallel(Ostro):
    """The model is told to make independent tool calls in one reply."""

    name: ClassVar[str] = "ostro+parallel-hint"
    plugins: ClassVar[tuple[tuple[type[BasePlugin[Any]], Any], ...]] = ((ParallelHint, None),)


class Searched(Ostro):
    """The tools are held back behind a search tool until the model finds them."""

    name: ClassVar[str] = "ostro+tool-search"
    plugins: ClassVar[tuple[tuple[type[BasePlugin[Any]], Any], ...]] = ((ToolSearch, None),)
