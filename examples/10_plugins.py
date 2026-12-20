"""Plugins: everything around the loop is a plugin in a kernel, yours included.

    ANTHROPIC_API_KEY=... uv run examples/10_plugins.py

A kernel holds plugins. Each one registers handlers on the events a run emits, such as
``RunTool`` for each tool call and ``StreamReply`` for each model reply, and wraps them the way
middleware does. Pass the kernel to a run and every plugin in it applies. Ostro's own live under
``ostro.plugins``: approvals, result limits, tool search, loop and injection guards, adaptive
effort, inherited history and durability. Writing one is a class with an ``apply`` method.
"""

import asyncio
import os
import time
from collections.abc import Awaitable, Callable

from ostro import Agent, tool
from ostro.kernel import BasePlugin, Context, Kernel, NoConfig
from ostro.messages import ToolResult
from ostro.plugins.guards import LoopGuard
from ostro.plugins.tools import Approvals, ApprovalsConfig, ResultLimits, ResultLimitsConfig
from ostro.providers import Anthropic
from ostro.tools import RunTool


@tool
async def read_log(service: str) -> str:
    """Read a service's log."""
    return "\n".join(f"{service}: request {number} served in 12 ms" for number in range(2_000))


@tool
async def restart(service: str) -> str:
    """Restart a service."""
    return f"{service} restarted."


class Timing(BasePlugin[NoConfig]):
    """Prints how long each tool call took: a plugin of your own."""

    async def apply(self, ctx: Context, config: NoConfig) -> None:
        """Wrap every tool call."""
        ctx.on(RunTool, self.timed)

    async def timed(
        self, event: RunTool, proceed: Callable[[RunTool], Awaitable[ToolResult]],
    ) -> ToolResult:
        """Run the call, and print its name and time."""
        started = time.perf_counter()
        result = await proceed(event)
        print(f"[{event.call.name} took {(time.perf_counter() - started) * 1000:.1f} ms]")
        return result


async def on_call_only(event: RunTool) -> str | None:
    """Refuse a restart unless the run's caller is on call, with the reason the model reads."""
    if event.call.name == "restart" and event.run.deps != "on-call":
        return "Only the engineer on call may restart a service. Ask them to."
    return None


async def main() -> None:
    """Run a triage task with approvals, a result limit, a loop guard and timing."""
    agent = Agent(
        provider=Anthropic(model="claude-opus-5-5", api_key=os.environ["ANTHROPIC_API_KEY"]),
        tools=[read_log, restart],
    )
    async with Kernel() as kernel:
        await kernel.load(Approvals, ApprovalsConfig(review=on_call_only))
        await kernel.load(ResultLimits, ResultLimitsConfig(max_chars=2_000))
        await kernel.load(LoopGuard)
        await kernel.load(Timing)

        run = await agent.run(
            "Check the billing service's log, then restart it.", deps="intern", kernel=kernel,
        )

    print(run.text)


if __name__ == "__main__":
    asyncio.run(main())
