"""Approvals — each tool call runs only once a review lets it."""

from collections.abc import Awaitable, Callable

from pydantic import BaseModel, Field

from ostro.kernel import BasePlugin, Context
from ostro.messages import Text, ToolResult
from ostro.tools import RunTool


class ApprovalsConfig(BaseModel):
    """What reviews each tool call."""

    review: Callable[[RunTool], Awaitable[str | None]] = Field(
        description="Called with each tool call before it runs. It returns None to let the call "
        "run, or why it may not, which the model reads as the call's result. It may take as long "
        "as a person takes to answer, and it lets a call that needs no approval through at once.",
    )


class Approvals(BasePlugin[ApprovalsConfig]):
    """Lets each tool call of a kernel's runs run only once ``review`` approves it."""

    async def apply(self, ctx: Context, config: ApprovalsConfig) -> None:
        """Put the review in front of every tool call."""
        ctx.on(RunTool, self.approve)

    async def approve(
        self, event: RunTool, proceed: Callable[[RunTool], Awaitable[ToolResult]],
    ) -> ToolResult:
        """Run the call when the review lets it, or answer it with the refusal."""
        refusal = await self.config.review(event)
        if refusal is None:
            return await proceed(event)
        return ToolResult(call_id=event.call.id, content=[Text(text=refusal)], is_error=True)
