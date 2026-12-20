"""The workflow and agent ``11_durable.py`` runs, in a module of their own.

Temporal re-imports a workflow's module inside its sandbox, so the workflow lives apart from the
script that starts the worker. The agent here is the one the workflow runs; the worker builds
its own copy with the API key, which never enters the workflow's history.
"""

from temporalio import workflow

with workflow.unsafe.imports_passed_through():
    from ostro import Agent, tool
    from ostro.kernel import Kernel
    from ostro.plugins.durability.temporal import Temporal
    from ostro.providers import Anthropic


@tool
async def forecast(city: str) -> str:
    """Get today's forecast for a city. Temperatures are Celsius."""
    return {"paris": "18 and sunny", "oslo": "3 and rain"}.get(city.lower(), "no forecast")


def forecaster(api_key: str = "kept on the worker") -> Agent:
    """Return the forecasting agent, holding ``api_key`` on the worker and none in the workflow."""
    return Agent(
        name="forecaster",
        provider=Anthropic(model="claude-opus-5-5", api_key=api_key),
        tools=[forecast],
    )


@workflow.defn
class Forecast:
    """Runs the forecaster on a prompt, durably."""

    @workflow.run
    async def run(self, prompt: str) -> str:
        """Return the agent's answer."""
        async with Kernel() as kernel:
            await kernel.load(Temporal())
            run = await forecaster().run(prompt, kernel=kernel)
        return run.text
