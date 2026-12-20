"""Durable runs: with Temporal, each reply and tool call is a step that survives a crash.

    temporal server start-dev
    ANTHROPIC_API_KEY=... uv run --extra temporal examples/11_durable.py

Run the agent inside a workflow, with ``Temporal`` among the run's plugins, as
``forecast_workflow.py`` does: each model reply and each tool call becomes an activity, retried
on failure and never run twice once it finishes. A worker restarted halfway through a run picks
it up where it stopped. The agent is the same one you run anywhere else. ``OstroPlugin`` on the
client registers the activities, which find the worker's copy of the agent by name, so the API
key stays on the worker and out of the workflow's history.
"""

import asyncio
import os
import uuid

from forecast_workflow import Forecast, forecaster
from temporalio.client import Client
from temporalio.worker import Worker

from ostro.plugins.durability.temporal import OstroPlugin


async def ask(client: Client, prompt: str) -> str:
    """Run a worker on ``client`` and the workflow on ``prompt``, and return its answer."""
    async with Worker(client, task_queue="forecasts", workflows=[Forecast]):
        return await client.execute_workflow(
            Forecast.run, prompt, id=f"forecast-{uuid.uuid4()}", task_queue="forecasts",
        )


async def main() -> None:
    """Connect to a local Temporal server with the worker's agent, and ask once."""
    agent = forecaster(os.environ["ANTHROPIC_API_KEY"])
    plugin = OstroPlugin(agent=lambda name, deps: agent)
    client = await Client.connect("localhost:7233", plugins=[plugin])
    print(await ask(client, "Should I take an umbrella in Paris or in Oslo today?"))


if __name__ == "__main__":
    asyncio.run(main())
