"""Loop guard — a call a run keeps repeating is refused, so the model moves on."""

from collections.abc import Awaitable, Callable

from pydantic import BaseModel, Field

from ostro.kernel import BasePlugin, Context
from ostro.messages import Text, ToolCall, ToolResult
from ostro.tools import RunTool


class LoopGuardConfig(BaseModel):
    """How often a run may repeat a call."""

    max_repeats: int = Field(
        default=3,
        description="How many times one run may make the same call: the same tool, with the "
        "same arguments. Each call past it is refused.",
    )


class LoopGuard(BasePlugin[LoopGuardConfig]):
    """Refuses a call a run has already made ``max_repeats`` times, telling the model why."""

    async def apply(self, ctx: Context, config: LoopGuardConfig) -> None:
        """Put the guard in front of every tool call."""
        ctx.on(RunTool, self.guard)

    async def guard(
        self, event: RunTool, proceed: Callable[[RunTool], Awaitable[ToolResult]],
    ) -> ToolResult:
        """Run the call, unless the run has made it more than ``max_repeats`` times now."""
        made = sum(
            1
            for message in event.run.added
            for part in message.parts
            if isinstance(part, ToolCall)
            and (part.name, part.arguments) == (event.call.name, event.call.arguments)
        )
        if made <= self.config.max_repeats:
            return await proceed(event)
        refusal = Text(
            text=f"This run has made this call {made} times with the same arguments, so it was "
            "not run again. Use what it returned before, or try something else.",
        )
        return ToolResult(call_id=event.call.id, content=[refusal], is_error=True)
