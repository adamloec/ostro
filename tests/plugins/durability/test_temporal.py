"""Temporal durability, on Temporal's own test server.

The server is a binary the Temporal SDK downloads the first time and keeps in the temporary
folder after that.
"""

import itertools
import re
import uuid
from collections.abc import AsyncGenerator
from typing import Any

import pytest
from temporalio.client import WorkflowExecutionStatus, WorkflowFailureError
from temporalio.exceptions import ActivityError, ApplicationError
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker

from ostro import Agent, MemoryStore
from ostro.agent import ContextRead
from ostro.ledgers import MemoryLedger
from ostro.lib.exceptions import ProviderError
from ostro.messages import Chunk, Message, Role, Text, ToolCall, ToolResult, Usage
from ostro.plugins.durability.temporal import OstroPlugin
from ostro.plugins.guards import InjectionScreen
from ostro.providers import Price, Prompt
from ostro.testing import Scripted, answering, calling
from tests.plugins.durability.workflows import (
    ApprovedForecast,
    Forecast,
    HandedOffForecast,
    Lead,
    Research,
    ScreenedForecast,
    lead,
    researcher,
    weather,
)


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


async def test_a_call_waits_in_the_workflow_for_a_persons_decision_or_is_refused_unanswered():
    paris = ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')
    rome = ToolCall(id="2", name="city_id", arguments='{"name": "Rome"}')
    provider = Scripted(replies=[calling(paris, rome), answering("Paris is paris_042.")])
    on_worker = weather.model_copy(update={"provider": provider, "store": MemoryStore()})
    queue = f"ostro-{uuid.uuid4()}"

    async with (
        await WorkflowEnvironment.start_time_skipping(
            plugins=[OstroPlugin(agent=lambda name, deps: on_worker)],
        ) as env,
        Worker(env.client, task_queue=queue, workflows=[ApprovedForecast]),
    ):
        handle = await env.client.start_workflow(
            ApprovedForecast.run, "Find Paris and Rome.", id=queue, task_queue=queue,
        )
        await handle.signal(ApprovedForecast.decide, args=["1", None])
        answer = await handle.result()

    assert answer == "Paris is paris_042."
    assert provider.prompts[1].messages[-1].parts == [
        ToolResult(call_id="1", content=[Text(text="paris_042")]),
        ToolResult(call_id="2", content=[Text(text="No one decided in time.")], is_error=True),
    ]


async def test_a_run_that_continues_as_new_finishes_as_one_that_does_not():
    looking = ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')
    on_worker: list[Agent] = []
    queue = f"ostro-{uuid.uuid4()}"
    transcripts, requests, ends = [], [], []

    async with (
        await WorkflowEnvironment.start_time_skipping(
            plugins=[OstroPlugin(agent=lambda name, deps: on_worker[-1])],
        ) as env,
        Worker(env.client, task_queue=queue, workflows=[Forecast, HandedOffForecast]),
    ):
        for flow in (Forecast, HandedOffForecast):
            provider = Scripted(replies=[calling(looking), answering("Paris is paris_042.")])
            store = MemoryStore()
            on_worker.append(weather.model_copy(update={"provider": provider, "store": store}))
            handle = await env.client.start_workflow(
                flow.run, "Find Paris.", id=f"{queue}-{flow.__name__}", task_queue=queue,
            )
            assert await handle.result() == "Paris is paris_042."
            transcripts.append(store.sessions["ada"])
            requests.append(provider.prompts)
            first = env.client.get_workflow_handle(handle.id, run_id=handle.first_execution_run_id)
            ends.append((await first.describe()).status)

    assert transcripts[0] == transcripts[1]
    assert requests[0] == requests[1]
    assert ends == [WorkflowExecutionStatus.COMPLETED, WorkflowExecutionStatus.CONTINUED_AS_NEW]


async def test_a_tool_that_orchestrates_runs_another_agent_as_a_child_workflow():
    asking = ToolCall(id="1", name="research", arguments='{"question": "Is Paris sunny?"}')
    leading = Scripted(replies=[calling(asking), answering("The researcher says so.")])
    researching = Scripted(replies=[answering("Sunny.")])
    agents = {
        "lead": lead.model_copy(update={"provider": leading}),
        "researcher": researcher.model_copy(update={"provider": researching}),
    }
    queue = f"ostro-{uuid.uuid4()}"

    async with (
        await WorkflowEnvironment.start_time_skipping(
            plugins=[OstroPlugin(agent=lambda name, deps: agents[name])],
        ) as env,
        Worker(env.client, task_queue=queue, workflows=[Lead, Research]),
    ):
        answer = await env.client.execute_workflow(
            Lead.run, "Is Paris sunny?", id=queue, task_queue=queue,
        )

    assert answer == "The researcher says so."
    assert researching.prompts[0].messages[-1].text == "Is Paris sunny?"
    found = ToolResult(call_id="1", content=[Text(text="Sunny.")])
    assert leading.prompts[1].messages[-1].parts == [found]


async def test_a_ledger_on_the_worker_charges_a_reply_and_refuses_the_next_without_a_retry():
    looking = ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')
    asked = calling(looking).model_copy(update={"usage": Usage(input_tokens=2_000)})
    provider = Scripted(replies=[asked, answering("Never sent.")], price=Price(input=1, output=1))
    ledger = MemoryLedger(scopes=lambda deps: [deps["user"]], limits_usd={"ada": 0.001})
    changes = {"provider": provider, "store": MemoryStore(), "ledger": ledger}
    on_worker = weather.model_copy(update=changes)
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
    assert isinstance(refused, ApplicationError) and refused.type == "LimitError"
    assert refused.non_retryable
    assert len(provider.prompts) == 1
    assert ledger.spent_usd == {"ada": 0.002}


async def test_a_long_result_is_cut_on_the_worker_and_kept_in_its_store():
    looking = ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')
    provider = Scripted(replies=[calling(looking), answering("Cut.")])
    store = MemoryStore()
    changes = {"provider": provider, "store": store, "result_chars": 5}
    on_worker = weather.model_copy(update=changes)
    queue = f"ostro-{uuid.uuid4()}"

    async with (
        await WorkflowEnvironment.start_time_skipping(
            plugins=[OstroPlugin(agent=lambda name, deps: on_worker)],
        ) as env,
        Worker(env.client, task_queue=queue, workflows=[Forecast]),
    ):
        await env.client.execute_workflow(Forecast.run, "Find Paris.", id=queue, task_queue=queue)

    assert "read_result" in [spec.name for spec in provider.prompts[0].tools]
    (cut,) = provider.prompts[1].messages[-1].parts
    assert isinstance(cut, ToolResult)
    seen = Message(role=Role.USER, parts=list(cut.content)).text
    assert seen.startswith("paris\n\n[Cut to the first 5 of 9 characters. Read on with")
    handle = re.search(r"handle (\S+),", seen)
    assert handle is not None and store.sessions[handle[1]][0].text == "paris_042"
