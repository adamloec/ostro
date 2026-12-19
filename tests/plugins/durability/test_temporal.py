"""Temporal durability, on Temporal's own test server.

The server is a binary the Temporal SDK downloads the first time and keeps in the temporary
folder after that.
"""

import uuid
from typing import Any

from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker

from ostro import MemoryStore
from ostro.messages import Chunk, Text, ToolCall, ToolResult
from ostro.plugins.durability.temporal import OstroPlugin
from tests.plugins.durability.workflows import Forecast, weather
from tests.scripted import Scripted, answering, calling


async def test_a_workflow_runs_each_reply_and_tool_call_as_an_activity():
    looking = ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')
    provider = Scripted(replies=[calling(looking), answering("Paris is paris_042.")])
    store = MemoryStore()
    on_worker = weather.model_copy(update={"provider": provider, "store": store})
    published: list[tuple[Chunk, Any]] = []

    async def publish(chunk: Chunk, deps: Any) -> None:
        published.append((chunk, deps))

    plugin = OstroPlugin(agent=lambda name, deps: on_worker, publish=publish)
    queue = f"ostro-{uuid.uuid4()}"

    async with (
        await WorkflowEnvironment.start_time_skipping(plugins=[plugin]) as env,
        Worker(env.client, task_queue=queue, workflows=[Forecast]),
    ):
        answer = await env.client.execute_workflow(
            Forecast.run, "Find Paris.", id=queue, task_queue=queue,
        )

    assert answer == "Paris is paris_042."
    assert len(provider.prompts) == 2
    found = ToolResult(call_id="1", content=[Text(text="paris_042")])
    assert provider.prompts[1].messages[-1].parts == [found]
    assert published and all(deps == {"user": "ada"} for _, deps in published)
    offered = [spec.name for spec in provider.prompts[0].tools]
    assert offered == ["city_id", "add", "fail", "picture"]
    assert len(store.sessions["ada"]) == 4
