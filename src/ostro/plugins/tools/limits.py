"""Result limits — a tool result too long for the model is cut down to its start."""

from collections.abc import Awaitable, Callable

from pydantic import BaseModel, Field

from ostro.kernel import BasePlugin, Context
from ostro.messages import Text, ToolCall, ToolResult
from ostro.tools import RunTool


class ResultLimitsConfig(BaseModel):
    """How long a tool result may be, and where the rest of a longer one goes."""

    max_chars: int = Field(
        default=20_000, description="The most text, in characters, a tool result keeps.",
    )
    keep: Callable[[ToolCall, str], Awaitable[str]] | None = Field(
        default=None,
        description="Called with the call and the whole text of a result that was cut. It keeps "
        "the text somewhere and returns how the model can read the rest, which follows the start "
        "of the text. None keeps nothing, and the note only says how much was cut.",
    )


class ResultLimits(BasePlugin[ResultLimitsConfig]):
    """Cuts the text of a tool result longer than ``max_chars`` down to its start.

    Files a result holds are kept as they are.
    """

    async def apply(self, ctx: Context, config: ResultLimitsConfig) -> None:
        """Put the limit around every tool call."""
        ctx.on(RunTool, self.limit)

    async def limit(
        self, event: RunTool, proceed: Callable[[RunTool], Awaitable[ToolResult]],
    ) -> ToolResult:
        """Run the call, and cut what it returns when its text is too long."""
        result = await proceed(event)
        text = "\n".join(part.text for part in result.content if isinstance(part, Text))
        limit = self.config.max_chars
        if len(text) <= limit:
            return result
        if self.config.keep is None:
            note = f"[Cut to the first {limit} of {len(text)} characters.]"
        else:
            note = await self.config.keep(event.call, text)
        files = [part for part in result.content if not isinstance(part, Text)]
        cut = Text(text=f"{text[:limit]}\n\n{note}")
        return result.model_copy(update={"content": [cut, *files]})
