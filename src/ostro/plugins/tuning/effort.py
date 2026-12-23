"""Adaptive effort — each request's effort is picked from where the run stands."""

from collections.abc import Awaitable, Callable
from dataclasses import replace

from pydantic import Field

from ostro.core.events import StreamReply
from ostro.core.kernel import BasePlugin, Context
from ostro.core.messages import Role, ToolResult
from ostro.core.prompt import Effort


class AdaptiveEffort(BasePlugin):
    """Picks each request's effort when the agent's settings name none.

    A run's first reply plans the work and gets ``start``; one that only goes on from tool
    results that all succeeded gets ``routine``; one after a failure, or any other message, such
    as one sent to the run as it goes, gets ``recovery``. A request that already names an effort
    keeps it.
    """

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

    async def apply(self, ctx: Context) -> None:
        """Pick the effort of every request."""
        ctx.on(StreamReply, self.pick)

    def effort(self, event: StreamReply) -> Effort:
        """Return the effort for the request: by whether it is the first, and what came last."""
        if not any(message.role is Role.ASSISTANT for message in event.run.added):
            return self.start
        last = event.prompt.messages[-1]
        results = [part for part in last.parts if isinstance(part, ToolResult)]
        if results and not any(result.is_error for result in results):
            return self.routine
        return self.recovery

    async def pick(
        self, event: StreamReply, proceed: Callable[[StreamReply], Awaitable[object]],
    ) -> object:
        """Set the request's effort, unless it names one."""
        if event.prompt.effort is not None:
            return await proceed(event)
        prompt = event.prompt.model_copy(update={"effort": self.effort(event)})
        return await proceed(replace(event, prompt=prompt))
