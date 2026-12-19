"""Adaptive effort — each request's effort is picked from where the run stands."""

from collections.abc import Awaitable, Callable

from pydantic import BaseModel, Field

from ostro.agent import StreamReply
from ostro.kernel import BasePlugin, Context
from ostro.messages import Role, ToolResult
from ostro.providers import Effort


class AdaptiveEffortConfig(BaseModel):
    """The effort for each place a run can be in."""

    start: Effort = Field(
        default=Effort.HIGH, description="The run's first reply, which plans the work.",
    )
    routine: Effort = Field(
        default=Effort.LOW, description="A reply after tool results that all succeeded.",
    )
    recovery: Effort = Field(
        default=Effort.HIGH,
        description="A reply after a failed tool call, or after anything else the run sent "
        "back, such as an answer that did not fit or the note to wrap up.",
    )


class AdaptiveEffort(BasePlugin[AdaptiveEffortConfig]):
    """Picks each request's effort when the agent's settings name none.

    A run's first reply plans the work and gets ``start``; one that only goes on from tool
    results that all succeeded gets ``routine``; one after a failure, or any other message the
    run sent, gets ``recovery``. A request that already names an effort keeps it.
    """

    async def apply(self, ctx: Context, config: AdaptiveEffortConfig) -> None:
        """Pick the effort of every request."""
        ctx.on(StreamReply, self.pick)

    def effort(self, event: StreamReply) -> Effort:
        """Return the effort for the request: by whether it is the first, and what came last."""
        if not any(message.role is Role.ASSISTANT for message in event.run.added):
            return self.config.start
        last = event.prompt.messages[-1]
        results = [part for part in last.parts if isinstance(part, ToolResult)]
        if results and not any(result.is_error for result in results):
            return self.config.routine
        return self.config.recovery

    async def pick(
        self, event: StreamReply, proceed: Callable[[StreamReply], Awaitable[object]],
    ) -> object:
        """Set the request's effort, unless it names one."""
        if event.prompt.effort is not None:
            return await proceed(event)
        prompt = event.prompt.model_copy(update={"effort": self.effort(event)})
        return await proceed(StreamReply(prompt, event.run))
