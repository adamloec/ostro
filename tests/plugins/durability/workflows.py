"""A workflow that runs an agent durably, for the Temporal plugin's tests."""

from temporalio import workflow

with workflow.unsafe.imports_passed_through():
    from ostro import Agent, tool
    from ostro.kernel import Kernel
    from ostro.plugins.durability.temporal import Temporal
    from tests.scripted import Scripted


@tool
async def city_id(name: str) -> str:
    """Find a city's id."""
    return f"{name.lower()}_042"


weather = Agent(name="weather", provider=Scripted(), tools=[city_id])
"""The workflow's agent. Its provider is never asked: the activities ask the worker's."""


@workflow.defn
class Forecast:
    """Runs the weather agent on a prompt, durably."""

    @workflow.run
    async def run(self, prompt: str) -> str:
        """Return the agent's answer."""
        async with Kernel() as kernel:
            await kernel.load(Temporal)
            run = await weather.run(prompt, deps={"user": "ada"}, kernel=kernel)
        return run.text
