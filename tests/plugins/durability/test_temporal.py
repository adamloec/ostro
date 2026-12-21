"""Temporal durability, on Temporal's own test server.

The server is a binary the Temporal SDK downloads the first time and keeps in the temporary
folder after that.
"""

import itertools
import uuid
from collections.abc import AsyncGenerator
from typing import Any

import pytest
from temporalio.client import WorkflowFailureError
from temporalio.exceptions import ActivityError, ApplicationError
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker

from ostro import Agent, MemoryStore
from ostro.agent import ContextRead
from ostro.lib.exceptions import ProviderError
from ostro.messages import Chunk, Text, ToolCall, ToolResult, Usage
from ostro.plugins.durability.temporal import OstroPlugin
from ostro.plugins.guards import InjectionScreen
from ostro.providers import Prompt
from ostro.testing import Scripted, answering, calling
from tests.plugins.durability.workflows import Forecast, ScreenedForecast, weather


class Refusing(Scripted):
    """Refuses every request as it stands, as a provider does a bad key."""

    async def stream(self, prompt: Prompt) -> AsyncGenerator[Chunk]:
        self.prompts.append(prompt)
        raise ProviderError("scripted answered 401: bad key", retryable=False)
        yield Chunk()


async def test_a_workflow_runs_each_reply_and_tool_call_as_an_activity():
    looking = ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')
    asked = calling(looking).model_copy(update={"usage": Usage(input_tokens=90, output_tokens=10)})
    replies = [asked, answering("Paris is paris_042.")]
    provider = Scripted(replies=replies, context_window=200_000)
    store = MemoryStore()
    on_worker = weather.model_copy(update={"provider": provider, "store": store})
    published: list[tuple[Chunk | ToolCall | ToolResult | ContextRead, Any]] = []

    async def publish(event: Chunk | ToolCall | ToolResult | ContextRead, deps: Any) -> None:
        published.append((event, deps))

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
    assert all(deps == {"user": "ada"} for _, deps in published)
    kinds = [kind for kind, _ in itertools.groupby(type(event) for event, _ in published)]
    assert kinds == [ContextRead, Chunk, ToolCall, ToolResult, ContextRead, Chunk]
    readings = [event for event, _ in published if isinstance(event, ContextRead)]
    assert readings == [ContextRead(None, 0, 200_000), ContextRead(None, 100, 200_000)]
    assert [event for event, _ in published if isinstance(event, ToolCall)] == [looking]
    offered = [spec.name for spec in provider.prompts[0].tools]
    assert offered == ["city_id", "add", "fail", "picture"]
    assert len(store.sessions["ada"]) == 4


async def test_an_injection_judges_request_is_an_activity_its_worker_answers():
    looking = ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')
    provider = Scripted(replies=[calling(looking), answering("It was withheld.")])
    on_worker = weather.model_copy(update={"provider": provider, "store": MemoryStore()})
    judge = Scripted(replies=[answering('{"risk": "high", "reason": "It gives orders."}')])
    judging = Agent(name=InjectionScreen.judging, provider=judge)

    def found(name: str, deps: Any) -> Agent:
        return judging if name == InjectionScreen.judging else on_worker

    queue = f"ostro-{uuid.uuid4()}"
    async with (
        await WorkflowEnvironment.start_time_skipping(plugins=[OstroPlugin(agent=found)]) as env,
        Worker(env.client, task_queue=queue, workflows=[ScreenedForecast]),
    ):
        answer = await env.client.execute_workflow(
            ScreenedForecast.run, "Find Paris.", id=queue, task_queue=queue,
        )

    assert answer == "It was withheld."
    assert len(judge.prompts) == 1
    assert "paris_042" in judge.prompts[0].messages[-1].text
    (withheld,) = provider.prompts[1].messages[-1].parts
    assert isinstance(withheld, ToolResult) and withheld.is_error


async def test_a_request_the_provider_refuses_fails_the_workflow_without_another_try():
    refusing = Refusing()
    on_worker = weather.model_copy(update={"provider": refusing, "store": MemoryStore()})
    queue = f"ostro-{uuid.uuid4()}"

    async with (
        await WorkflowEnvironment.start_time_skipping(
            plugins=[OstroPlugin(agent=lambda name, deps: on_worker)],
        ) as env,
        Worker(env.client, task_queue=queue, workflows=[Forecast]),
    ):
        with pytest.raises(WorkflowFailureError) as failed:
            await env.client.execute_workflow(
                Forecast.run, "Find Paris.", id=queue, task_queue=queue,
            )

    activity = failed.value.cause
    assert isinstance(activity, ActivityError)
    refused = activity.cause
    assert isinstance(refused, ApplicationError) and refused.type == "ProviderError"
    assert refused.non_retryable
    assert len(refusing.prompts) == 1
