"""A workflow that runs an agent durably, for the Temporal plugin's tests."""

import sys
from pathlib import Path

from temporalio import workflow

with workflow.unsafe.imports_passed_through():
    from ostro import Agent, MemoryStore, tool
    from ostro.kernel import Kernel
    from ostro.mcp import StdioServer
    from ostro.plugins.durability.temporal import Temporal
    from ostro.plugins.guards import InjectionScreen
    from ostro.plugins.observability import Tracing
    from tests.scripted import Scripted


@tool
async def city_id(name: str) -> str:
    """Find a city's id."""
    return f"{name.lower()}_042"


weather = Agent(
    name="weather",
    provider=Scripted(),
    tools=[
        city_id,
        StdioServer(
            command=[sys.executable, str(Path(__file__).parents[2] / "mcp_server.py"), "--modern"],
        ),
    ],
    store=MemoryStore(),
)
"""The workflow's agent. Its provider, MCP server and store are never used in the workflow: the
activities use the worker's."""


@workflow.defn
class Forecast:
    """Runs the weather agent on a prompt, durably."""

    @workflow.run
    async def run(self, prompt: str) -> str:
        """Return the agent's answer."""
        async with Kernel() as kernel:
            await kernel.load(Temporal())
            run = await weather.run(prompt, deps={"user": "ada"}, session="ada", kernel=kernel)
        return run.text


@workflow.defn
class TracedForecast:
    """Runs the weather agent on a prompt, durably, traced through the global tracer provider."""

    @workflow.run
    async def run(self, prompt: str) -> str:
        """Return the agent's answer."""
        async with Kernel() as kernel:
            await kernel.load(Temporal())
            await kernel.load(Tracing())
            run = await weather.run(prompt, deps={"user": "ada"}, session="ada", kernel=kernel)
        return run.text


@workflow.defn
class ScreenedForecast:
    """Runs the weather agent on a prompt, durably, with a judge screening its tool results."""

    @workflow.run
    async def run(self, prompt: str) -> str:
        """Return the agent's answer."""
        async with Kernel() as kernel:
            await kernel.load(Temporal())
            await kernel.load(InjectionScreen(judge=Scripted()))
            run = await weather.run(prompt, deps={"user": "ada"}, session="ada", kernel=kernel)
        return run.text
