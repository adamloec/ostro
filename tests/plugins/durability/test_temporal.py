"""Temporal durability, on Temporal's own test server.

The server is a binary the Temporal SDK downloads the first time and keeps in the temporary
folder after that.
"""

import asyncio
import base64
import itertools
import json
import re
import uuid
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest
from pydantic import ConfigDict, Field
from temporalio.api.common.v1 import Payload
from temporalio.client import Client, WorkflowExecutionStatus, WorkflowFailureError
from temporalio.contrib.pydantic import pydantic_data_converter
from temporalio.converter import (
    DataConverter,
    ExternalStorage,
    PayloadCodec,
    StorageDriver,
    StorageDriverClaim,
    StorageDriverRetrieveContext,
    StorageDriverStoreContext,
)
from temporalio.exceptions import ActivityError, ApplicationError, CancelledError
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker

from ostro import (
    Agent,
    Chunk,
    Compaction,
    ContextRead,
    File,
    Message,
    Role,
    Run,
    StopReason,
    Text,
    ToolCall,
    ToolResult,
    Usage,
    tool,
)
from ostro.lib.exceptions import ProviderError
from ostro.plugins.durability import Offer
from ostro.plugins.durability.temporal import OstroPlugin, ReplyStep
from ostro.plugins.guards import InjectionScreen
from ostro.plugins.workspaces import LocalWorkspace
from ostro.providers import Price, Prompt
from ostro.storage import MemoryLedger, MemoryStore
from ostro.testing import Scripted, answering, calling
from ostro_coding import Coding
from tests.core.test_program import Hosting, finding, result, running
from tests.plugins.durability.workflows import (
    ApprovedForecast,
    Delegate,
    Forecast,
    HandedOffForecast,
    HostedForecast,
    Lead,
    MovedForecast,
    Repair,
    Research,
    ScreenedForecast,
    ShapedForecast,
    StoppableForecast,
    SummedForecast,
    chief,
    coder,
    hosted,
    lead,
    researcher,
    scout,
    weather,
)


class Refusing(Scripted):
    """Refuses every request as it stands, as a provider does a bad key."""

    async def stream(self, prompt: Prompt) -> AsyncGenerator[Chunk]:
        self.prompts.append(prompt)
        raise ProviderError("scripted answered 401: bad key", retryable=False)
        yield Chunk()


class Lost(MemoryStore):
    """Loses its worker once, just after it wrote the message at ``place``."""

    place: int

    async def append(self, session: str, messages: Sequence[Message], at: int) -> None:
        await super().append(session, messages, at)
        if session == "ada" and at == self.place:
            self.place = -1
            raise ConnectionError("The worker was lost")


class Sealed(PayloadCodec):
    """Stands for a client's encryption: turns each payload's bytes around."""

    async def encode(self, payloads: Sequence[Payload]) -> list[Payload]:
        return [Payload(data=payload.SerializeToString()[::-1]) for payload in payloads]

    async def decode(self, payloads: Sequence[Payload]) -> list[Payload]:
        return [Payload.FromString(payload.data[::-1]) for payload in payloads]


class Shelf(StorageDriver):
    """Stands for a client's storage for large payloads: keeps them in memory."""

    def __init__(self) -> None:
        self.held: list[Payload] = []

    def name(self) -> str:
        return "shelf"

    async def store(
        self, context: StorageDriverStoreContext, payloads: Sequence[Payload],
    ) -> list[StorageDriverClaim]:
        self.held.extend(payloads)
        first = len(self.held) - len(payloads)
        return [StorageDriverClaim({"at": str(first + at)}) for at in range(len(payloads))]

    async def retrieve(
        self, context: StorageDriverRetrieveContext, claims: Sequence[StorageDriverClaim],
    ) -> list[Payload]:
        return [self.held[int(claim.claim_data["at"])] for claim in claims]


@asynccontextmanager
async def serving(on_worker: Agent, flow: type) -> AsyncGenerator[tuple[Client, str]]:
    """Run a worker for ``flow`` whose agent is ``on_worker``: yield its client and queue."""
    plugin, queue = OstroPlugin(agent=lambda name, given: on_worker), f"ostro-{uuid.uuid4()}"
    async with (
        await WorkflowEnvironment.start_time_skipping(plugins=[plugin]) as env,
        Worker(env.client, task_queue=queue, workflows=[flow]),
    ):
        yield env.client, queue


async def test_a_workflow_runs_each_reply_and_tool_call_as_an_activity():
    looking = ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')
    asked = calling(looking).model_copy(update={"usage": Usage(input_tokens=90, output_tokens=10)})
    replies = [asked, answering("Paris is paris_042.")]
    provider = Scripted(replies=replies, context_window=200_000)
    store = MemoryStore()
    on_worker = weather.model_copy(update={"provider": provider, "store": store})
    published: list[tuple[Chunk | ToolCall | ToolResult | ContextRead, Any]] = []

    async def publish(event: Chunk | ToolCall | ToolResult | ContextRead, given: Any) -> None:
        published.append((event, given))

    plugin = OstroPlugin(agent=lambda name, given: on_worker, publish=publish)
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
    assert all(given == {"user": "ada"} for _, given in published)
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

    def found(name: str, given: Any) -> Agent:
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
    assert judge.prompts[0].messages[0].role is Role.SYSTEM
    (withheld,) = provider.prompts[1].messages[-1].parts
    assert isinstance(withheld, ToolResult) and withheld.is_error


async def test_a_request_the_provider_refuses_fails_the_workflow_without_another_try():
    refusing = Refusing()
    on_worker = weather.model_copy(update={"provider": refusing, "store": MemoryStore()})
    queue = f"ostro-{uuid.uuid4()}"

    async with (
        await WorkflowEnvironment.start_time_skipping(
            plugins=[OstroPlugin(agent=lambda name, given: on_worker)],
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
            plugins=[OstroPlugin(agent=lambda name, given: on_worker)],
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
            plugins=[OstroPlugin(agent=lambda name, given: on_worker[-1])],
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
            plugins=[OstroPlugin(agent=lambda name, given: agents[name])],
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


@pytest.mark.parametrize("refuse", [False, True])
async def test_an_agent_among_a_durable_runs_tools_works_in_the_same_workflow(refuse):
    ten = Usage(input_tokens=9, output_tokens=1)
    asking = ToolCall(id="1", name="scout", arguments='{"task": "Find Paris."}')
    looking = ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')
    leading = Scripted(price=Price(input=1, output=1), replies=[
        calling(asking).model_copy(update={"usage": ten}), answering("paris_042", ten),
    ])
    scouting = Scripted(price=Price(input=1, output=1), replies=[
        calling(looking).model_copy(update={"usage": ten}), answering("It is paris_042.", ten),
    ])
    store, ledger = MemoryStore(), MemoryLedger()
    helper = scout.model_copy(update={"provider": scouting})
    on_worker = chief.model_copy(update={
        "provider": leading, "tools": [helper], "store": store, "ledger": ledger,
        "scopes": ["ada"],
    })
    named: list[str] = []
    shown: list[Any] = []

    def found(name: str, given: Any) -> Agent:
        named.append(name)
        return on_worker

    async def publish(event: Any, given: Any) -> None:
        shown.append(event)

    queue = f"ostro-{uuid.uuid4()}"
    async with (
        await WorkflowEnvironment.start_time_skipping(
            plugins=[OstroPlugin(agent=found, publish=publish)],
        ) as env,
        Worker(env.client, task_queue=queue, workflows=[Delegate], max_cached_workflows=0),
    ):
        text, total = await env.client.execute_workflow(
            Delegate.run, args=["Where is Paris?", refuse], id=queue, task_queue=queue,
        )

    assert (text, total) == ("paris_042", 40)
    assert set(named) == {"chief"}
    read = scouting.prompts[1].messages[-1].parts[0].content[0].text
    assert read == ("Not for the scout." if refuse else "paris_042")
    assert leading.prompts[1].messages[-1].parts[0].content == [Text(text="It is paris_042.")]
    assert store.sessions["s"][2].beside.total == 20
    assert ledger.spent_usd["ada"] == pytest.approx(40 / 1_000_000)
    assert "It is" not in "".join(
        event.text or getattr(event.part, "text", "") for event in shown if isinstance(event, Chunk)
    )


async def test_a_durable_run_reads_why_its_helper_failed():
    asking = ToolCall(id="1", name="scout", arguments='{"task": "Find Paris."}')
    leading = Scripted(replies=[calling(asking), answering("It failed.")])
    on_worker = chief.model_copy(update={
        "provider": leading, "store": MemoryStore(),
        "tools": [scout.model_copy(update={"provider": Refusing()})],
    })
    queue = f"ostro-{uuid.uuid4()}"
    async with (
        await WorkflowEnvironment.start_time_skipping(
            plugins=[OstroPlugin(agent=lambda name, given: on_worker)],
        ) as env,
        Worker(env.client, task_queue=queue, workflows=[Delegate]),
    ):
        await env.client.execute_workflow(
            Delegate.run, args=["Go", False], id=queue, task_queue=queue,
        )

    [result] = leading.prompts[1].messages[-1].parts
    assert result.is_error and "scripted answered 401: bad key" in result.content[0].text


@dataclass
class Traveler:
    user: str

    @tool
    async def city_id(self, name: str) -> str:
        """Find a city's id."""
        return f"{name.lower()}_{self.user}"


async def test_a_workers_agent_is_made_from_what_the_workflow_gave_and_its_tools_hold_it():
    looking = ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')
    provider = Scripted(replies=[calling(looking), answering("Found.")])
    store = MemoryStore()

    def found(name: str, given: Traveler) -> Agent:
        return Agent(name=name, provider=provider, store=store, tools=[given.city_id])

    plugin, queue = OstroPlugin(agent=found, given_type=Traveler), f"ostro-{uuid.uuid4()}"

    async with (
        await WorkflowEnvironment.start_time_skipping(plugins=[plugin]) as env,
        Worker(env.client, task_queue=queue, workflows=[Forecast]),
    ):
        await env.client.execute_workflow(Forecast.run, "Find Paris.", id=queue, task_queue=queue)

    assert [spec.name for spec in provider.prompts[0].tools] == ["city_id"]
    result = ToolResult(call_id="1", content=[Text(text="paris_ada")])
    assert provider.prompts[1].messages[-1].parts == [result]


async def test_a_ledger_on_the_worker_charges_a_reply_and_refuses_the_next_without_a_retry():
    looking = ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')
    asked = calling(looking).model_copy(update={"usage": Usage(input_tokens=2_000)})
    provider = Scripted(replies=[asked, answering("Never sent.")], price=Price(input=1, output=1))
    ledger = MemoryLedger(limits_usd={"ada": 0.001})
    changes = {"provider": provider, "store": MemoryStore(), "ledger": ledger}

    def found(name: str, given: dict[str, str]) -> Agent:
        return weather.model_copy(update={**changes, "scopes": [given["user"]]})

    queue = f"ostro-{uuid.uuid4()}"

    async with (
        await WorkflowEnvironment.start_time_skipping(
            plugins=[OstroPlugin(agent=found)],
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
            plugins=[OstroPlugin(agent=lambda name, given: on_worker)],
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


async def test_a_workers_plugins_offer_their_tools_skills_and_instructions(tmp_path: Path):
    (tmp_path / "AGENTS.md").write_text("Say please.")
    (tmp_path / "notes.txt").write_text("The sky is green.")
    editing = {"path": "notes.txt", "old": "green", "new": "blue"}
    calls = [
        ToolCall(id="1", name="read", arguments='{"path": "notes.txt"}'),
        ToolCall(id="2", name="edit", arguments=json.dumps(editing)),
        ToolCall(id="3", name="skill", arguments='{"name": "commit"}'),
    ]
    provider = Scripted(replies=[*(calling(call) for call in calls), answering("Fixed.")])
    on_worker = coder.model_copy(update={"provider": provider})
    plugin = OstroPlugin(
        agent=lambda name, given: on_worker,
        plugins=lambda name, given: [LocalWorkspace(root=Path(given["repo"])), Coding()],
    )
    queue = f"ostro-{uuid.uuid4()}"

    async with (
        await WorkflowEnvironment.start_time_skipping(plugins=[plugin]) as env,
        Worker(env.client, task_queue=queue, workflows=[Repair]),
    ):
        answer = await env.client.execute_workflow(
            Repair.run, args=["Fix the notes.", str(tmp_path)], id=queue, task_queue=queue,
        )

    assert answer == "Fixed."
    assert (tmp_path / "notes.txt").read_text() == "The sky is blue."
    first, *_, last = provider.prompts
    offered = [spec.name for spec in first.tools]
    assert offered == ["read", "glob", "grep", "write", "edit", "run", "skill"]
    briefing = first.messages[0].text
    parts = [Coding.prompt, "Say please.", "Fix what is asked.", "- commit:"]
    places = [briefing.index(part) for part in parts]
    assert places == sorted(places)
    results = [message.parts[0] for message in last.messages if message.role is Role.USER][1:]
    assert not any(isinstance(result, ToolResult) and result.is_error for result in results)
    assert len(results) == 3


async def test_a_durable_reply_changes_files_in_the_order_the_model_sent_the_calls(tmp_path: Path):
    (tmp_path / "notes.txt").write_text("The sky is green.")
    calls = [
        ToolCall(id=str(at), name=name, arguments=json.dumps(arguments))
        for at, (name, arguments) in enumerate([
            ("edit", {"path": "notes.txt", "old": "green", "new": "blue"}),
            ("edit", {"path": "notes.txt", "old": "sky", "new": "sea"}),
            ("run", {"command": "cat notes.txt"}),
        ])
    ]
    provider = Scripted(replies=[calling(*calls), answering("Fixed.")])
    on_worker = coder.model_copy(update={"provider": provider})
    plugin = OstroPlugin(
        agent=lambda name, given: on_worker,
        plugins=lambda name, given: [LocalWorkspace(root=Path(given["repo"])), Coding()],
    )
    queue = f"ostro-{uuid.uuid4()}"

    async with (
        await WorkflowEnvironment.start_time_skipping(plugins=[plugin]) as env,
        Worker(env.client, task_queue=queue, workflows=[Repair]),
    ):
        await env.client.execute_workflow(
            Repair.run, args=["Fix the notes.", str(tmp_path)], id=queue, task_queue=queue,
        )

    printed = provider.prompts[1].messages[-1].parts[-1]
    assert isinstance(printed, ToolResult)
    assert printed.content == [Text(text="Exit code 0\nThe sea is blue.")]


async def test_a_reply_step_carries_only_what_the_session_does_not_hold():
    looking = ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')
    provider = Scripted(replies=[calling(looking), answering("Paris is paris_042.")])
    store = MemoryStore()
    earlier = [Agent.asking("Hi."), answering("Hello.")]
    await store.append("ada", earlier, at=0)
    on_worker = weather.model_copy(update={"provider": provider, "store": store})

    async with serving(on_worker, Forecast) as (client, queue):
        handle = await client.start_workflow(
            Forecast.run, "Find Paris.", id=queue, task_queue=queue,
        )
        await handle.result()
        events = (await handle.fetch_history()).events

    scheduled = [
        event.activity_task_scheduled_event_attributes
        for event in events
        if event.HasField("activity_task_scheduled_event_attributes")
    ]
    names = [activity.activity_type.name for activity in scheduled]
    assert names == ["ostro.offer", "ostro.reply", "ostro.tool", "ostro.reply"]
    converter = pydantic_data_converter.payload_converter
    [last] = converter.from_payloads(scheduled[-1].input.payloads, [ReplyStep])
    assert last.messages == [0, 1, 2, 3, 4]
    assert last.tools == ["city_id", "add", "fail", "picture"]
    assert [message.parts for message in last.unkept] == [
        [ToolResult(call_id="1", content=[Text(text="paris_042")])],
    ]
    assert provider.prompts[1].messages == store.sessions["ada"][:5]
    assert [spec.description for spec in provider.prompts[1].tools][0] == "Find a city's id."


@pytest.mark.parametrize("place", [0, 1])
async def test_a_step_that_loses_its_worker_keeps_and_asks_for_nothing_twice(place: int):
    looking = ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')
    provider = Scripted(replies=[calling(looking), answering("Paris is paris_042.")])
    store = Lost(place=place)
    on_worker = weather.model_copy(update={"provider": provider, "store": store})

    async with serving(on_worker, Forecast) as (client, queue):
        answer = await client.execute_workflow(
            Forecast.run, "Find Paris.", id=queue, task_queue=queue,
        )

    assert answer == "Paris is paris_042."
    assert store.place == -1 and len(provider.prompts) == 2
    roles = [message.role for message in store.sessions["ada"]]
    assert roles == [Role.USER, Role.ASSISTANT, Role.USER, Role.ASSISTANT]


async def test_a_run_whose_session_another_run_wrote_to_fails_without_a_retry():
    store = MemoryStore()

    class Interrupted(Scripted):
        """Has another run write to the session while it replies."""

        async def stream(self, prompt: Prompt) -> AsyncGenerator[Chunk]:
            await store.append("ada", [Agent.asking("Me too.")], at=1)
            async for chunk in super().stream(prompt):
                yield chunk

    provider = Interrupted(replies=[answering("Hello.")])
    on_worker = weather.model_copy(update={"provider": provider, "store": store})

    async with serving(on_worker, Forecast) as (client, queue):
        with pytest.raises(WorkflowFailureError) as failed:
            await client.execute_workflow(Forecast.run, "Hi.", id=queue, task_queue=queue)

    assert isinstance(failed.value.cause, ActivityError)
    refused = failed.value.cause.cause
    assert isinstance(refused, ApplicationError) and refused.type == "ConflictError"
    assert len(provider.prompts) == 1
    assert [message.text for message in store.sessions["ada"]] == ["Hi.", "Me too."]


async def test_a_conversation_summed_up_keeps_the_summary_and_not_the_reply_that_wrote_it():
    looking = ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')
    asked = calling(looking).model_copy(update={"usage": Usage(input_tokens=90, output_tokens=20)})
    provider = Scripted(replies=[asked, answering("Paris: 042."), answering("It is 042.")])
    store = MemoryStore()
    on_worker = weather.model_copy(update={"provider": provider, "store": store})

    async with serving(on_worker, SummedForecast) as (client, queue):
        answer = await client.execute_workflow(
            SummedForecast.run, "Find Paris.", id=queue, task_queue=queue,
        )

    assert answer == "It is 042."
    session = store.sessions["ada"]
    assert [message.summary for message in session] == [False, False, False, True, False]
    assert session[3].parts == [
        Compaction(text=Agent.summarized + "Paris: 042."),
        Text(text=Run.wrote + "Find Paris."),
    ]
    assert provider.prompts[2].messages == [session[3]]


@pytest.mark.parametrize("flow", [SummedForecast, MovedForecast])
async def test_a_new_prompt_is_kept_whole_after_a_summary_of_its_session(flow):
    provider = Scripted(replies=[answering("Rome: 042."), answering("It is 042.")])
    store = MemoryStore()
    earlier = [Agent.asking("Find Rome."), answering("Found.", Usage(input_tokens=60))]
    await store.append("ada", earlier, at=0)
    on_worker = weather.model_copy(update={"provider": provider, "store": store})

    async with serving(on_worker, flow) as (client, queue):
        answer = await client.execute_workflow(
            flow.run, "Find Paris.", id=queue, task_queue=queue,
        )

    assert answer == "It is 042."
    *before, summary, prompt, _ = store.sessions["ada"]
    assert before == earlier
    assert summary.parts == [
        Compaction(text=Agent.summarized + "Rome: 042."),
        Text(text=Run.wrote + "Find Rome."),
    ]
    assert prompt == Agent.asking("Find Paris.")
    assert provider.prompts[0].messages[:-1] == earlier
    assert provider.prompts[1].messages == [summary, prompt]


async def test_a_session_needs_a_store_on_the_worker_too():
    on_worker = weather.model_copy(update={"provider": Scripted(), "store": None})

    async with serving(on_worker, Forecast) as (client, queue):
        with pytest.raises(WorkflowFailureError) as failed:
            await client.execute_workflow(Forecast.run, "Hi.", id=queue, task_queue=queue)

    assert isinstance(failed.value.cause, ActivityError)
    assert "weather has no store on this worker" in str(failed.value.cause.cause)


async def test_a_clients_encryption_and_its_storage_for_large_payloads_stay_in_use():
    looking = ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')
    provider = Scripted(replies=[calling(looking), answering("Paris is paris_042.")])
    store, shelf = MemoryStore(), Shelf()
    await store.append("ada", [Agent.asking("word " * 100_000), answering("Noted.")], at=0)
    on_worker = weather.model_copy(update={"provider": provider, "store": store})
    given = replace(
        DataConverter.default,
        payload_codec=Sealed(),
        external_storage=ExternalStorage(drivers=[shelf]),
    )
    plugin, queue = OstroPlugin(agent=lambda name, given: on_worker), f"ostro-{uuid.uuid4()}"

    async with await WorkflowEnvironment.start_time_skipping(
        data_converter=given, plugins=[plugin],
    ) as env, Worker(env.client, task_queue=queue, workflows=[Forecast]):
        handle = await env.client.start_workflow(
            Forecast.run, "Find Paris.", id=queue, task_queue=queue,
        )
        answer = await handle.result()
        events = (await handle.fetch_history()).events

    assert answer == "Paris is paris_042."
    assert len(shelf.held) == 1 and sum(event.ByteSize() for event in events) < 50_000
    assert not any(b"Paris" in event.SerializeToString() for event in events)


async def test_a_long_session_summed_up_goes_on_from_its_summary():
    earlier = [Agent.asking("Hi."), answering("Hello."), Agent.asking("Find Rome.")]
    notes = Message(role=Role.USER, parts=[Text(text="Rome is rome_042.")], summary=True)
    later = [answering("Found it."), Agent.asking("Thanks."), answering("Sure.")]
    looking = ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')
    provider = Scripted(replies=[calling(looking), answering("Paris is paris_042.")])
    store = MemoryStore()
    await store.append("ada", [*earlier, notes, *later], at=0)
    on_worker = weather.model_copy(update={"provider": provider, "store": store})

    async with serving(on_worker, Forecast) as (client, queue):
        handle = await client.start_workflow(
            Forecast.run, "Find Paris.", id=queue, task_queue=queue,
        )
        await handle.result()
        events = (await handle.fetch_history()).events

    assert provider.prompts[0].messages == [notes, *later, Agent.asking("Find Paris.")]
    assert [message.text for message in store.sessions["ada"][7:]] == [
        "Find Paris.", "", "", "Paris is paris_042.",
    ]
    assert not any(b"Hello." in event.SerializeToString() for event in events)


@pytest.mark.parametrize(
    ("kinds", "start"),
    [("", 0), ("p.p.", 0), ("p.p.s.", 2), ("p.s.p.s.p.", 6), (".s.", 1)],
)
def test_a_run_goes_on_from_the_latest_summary_or_the_prompt_summed_up_since(kinds, start):
    made = {"p": {"starts_run": True}, "s": {"summary": True}, ".": {}}
    session = [Message(role=Role.USER, **made[kind]) for kind in kinds]
    offer = Offer()

    offer.goes_on(session)

    assert offer.start == start and offer.history == session[start:]


async def test_an_answer_is_held_to_a_json_schema_in_a_workflow():
    provider = Scripted(replies=[answering('{"id": 42}'), answering('{"id": "paris_042"}')])
    on_worker = weather.model_copy(update={"provider": provider})

    async with serving(on_worker, ShapedForecast) as (client, queue):
        answer = await client.execute_workflow(
            ShapedForecast.run, "Find Paris.", id=queue, task_queue=queue,
        )

    assert answer == {"id": "paris_042"}
    assert "42 is not of type 'string'" in provider.prompts[1].messages[-1].text


class Slow(Scripted):
    """Streams the start of a reply it never finishes, and says when it began and ended."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    began: asyncio.Event = Field(default_factory=asyncio.Event)
    ended: asyncio.Event = Field(default_factory=asyncio.Event)

    async def stream(self, prompt: Prompt) -> AsyncGenerator[Chunk]:
        """Stream the start of an answer, and hang."""
        try:
            yield Chunk(index=0, part=Text(text="Paris is"))
            self.began.set()
            await asyncio.Event().wait()
        finally:
            self.ended.set()


async def test_a_stopped_run_ends_its_reply_step_and_keeps_the_text_it_had():
    provider, store = Slow(), MemoryStore()
    on_worker = weather.model_copy(update={"provider": provider, "store": store})

    async with serving(on_worker, StoppableForecast) as (client, queue):
        handle = await client.start_workflow(
            StoppableForecast.run, "Find Paris.", id=queue, task_queue=queue,
        )
        await provider.began.wait()
        await handle.signal(StoppableForecast.stop)
        async with asyncio.timeout(10):
            said = await handle.result()

    assert said == ["Find Paris.", "Paris is"] and provider.ended.is_set()
    asked, reply = store.sessions["ada"]
    assert asked == Agent.asking("Find Paris.")
    assert reply.text == "Paris is" and reply.stop is StopReason.STOPPED


async def test_a_message_signalled_to_a_durable_run_is_read_with_its_next_reply():
    began, signalled = asyncio.Event(), asyncio.Event()

    @tool
    async def city_id(name: str) -> str:
        """Look for a city until a message is sent."""
        began.set()
        await signalled.wait()
        return "paris_042"

    looking = ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')
    provider = Scripted(replies=[calling(looking), answering("Both found.")])
    store = MemoryStore()
    on_worker = weather.model_copy(
        update={"provider": provider, "store": store, "tools": [city_id]},
    )

    async with serving(on_worker, StoppableForecast) as (client, queue):
        handle = await client.start_workflow(
            StoppableForecast.run, "Find Paris.", id=queue, task_queue=queue,
        )
        await began.wait()
        await handle.signal(StoppableForecast.send, "And Oslo.")
        signalled.set()
        async with asyncio.timeout(10):
            said = await handle.result()

    assert said == ["Find Paris.", "", "", "And Oslo.", "Both found."]
    assert provider.prompts[1].messages[-1].text == "And Oslo."
    assert [message.text for message in store.sessions["ada"]] == said


async def test_a_stopped_run_cancels_its_tool_step_and_answers_the_call():
    began, ended = asyncio.Event(), asyncio.Event()

    @tool
    async def city_id(name: str) -> str:
        """Look for a city forever."""
        try:
            began.set()
            await asyncio.Event().wait()
            return "Never."
        finally:
            ended.set()

    looking = ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')
    provider, store = Scripted(replies=[calling(looking)]), MemoryStore()
    on_worker = weather.model_copy(
        update={"provider": provider, "store": store, "tools": [city_id]},
    )

    async with serving(on_worker, StoppableForecast) as (client, queue):
        handle = await client.start_workflow(
            StoppableForecast.run, "Find Paris.", id=queue, task_queue=queue,
        )
        await began.wait()
        await handle.signal(StoppableForecast.stop)
        async with asyncio.timeout(10):
            await handle.result()
            await ended.wait()

    (unfinished,) = store.sessions["ada"][-1].parts
    assert isinstance(unfinished, ToolResult) and unfinished.is_error
    assert unfinished.content == [Text(text=Run.unfinished)]


async def test_a_cancelled_workflow_is_cancelled_and_keeps_the_text_it_had():
    provider, store = Slow(), MemoryStore()
    on_worker = weather.model_copy(update={"provider": provider, "store": store})

    async with serving(on_worker, StoppableForecast) as (client, queue):
        handle = await client.start_workflow(
            StoppableForecast.run, "Find Paris.", id=queue, task_queue=queue,
        )
        await provider.began.wait()
        await handle.cancel()
        with pytest.raises(WorkflowFailureError) as failed:
            async with asyncio.timeout(10):
                await handle.result()

    assert isinstance(failed.value.cause, CancelledError)
    assert [message.text for message in store.sessions["ada"]] == ["Find Paris.", "Paris is"]


async def test_files_are_loaded_on_the_worker_and_stay_out_of_the_workflows_history():
    async def load(file: File) -> File:
        return File(media_type=file.media_type, data=b"ada: 4417")

    looking = ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')
    provider, store = Scripted(replies=[calling(looking), answering("4417.")]), MemoryStore()
    note = File(media_type="text/plain", url="doc:note")
    await store.append("ada", [Agent.asking([note]), answering("Noted.")], at=0)
    on_worker = weather.model_copy(
        update={"provider": provider, "store": store, "load_file": load},
    )

    async with serving(on_worker, Forecast) as (client, queue):
        handle = await client.start_workflow(
            Forecast.run, "What does the note say?", id=queue, task_queue=queue,
        )
        await handle.result()
        events = (await handle.fetch_history()).events

    sent = File(media_type="text/plain", data=b"ada: 4417")
    assert [prompt.messages[0].parts for prompt in provider.prompts] == [[sent], [sent]]
    assert store.sessions["ada"][0].parts == [note]
    encoded = base64.b64encode(b"ada: 4417")
    assert not any(encoded in event.SerializeToString() for event in events)


async def test_a_program_is_held_by_one_worker_and_its_run_goes_as_any_other_does():
    used = {"usage": Usage(input_tokens=90, output_tokens=10)}
    asked = calling(running("own"), finding("theirs")).model_copy(update=used)
    provider = Hosting(
        aside=[running("aside")], replies=[asked, answering("Done.")],
        price=Price(input=1, output=1),
    )
    store, ledger = MemoryStore(), MemoryLedger()
    on_worker = hosted.model_copy(
        update={"provider": provider, "store": store, "ledger": ledger, "scopes": ["ada"]},
    )
    published: list[Any] = []

    async def publish(event: Any, given: Any) -> None:
        published.append(event)

    plugin = OstroPlugin(agent=lambda name, given: on_worker, publish=publish)
    queue = f"ostro-{uuid.uuid4()}"
    async with (
        await WorkflowEnvironment.start_time_skipping(plugins=[plugin]) as env,
        Worker(env.client, task_queue=queue, workflows=[HostedForecast]),
    ):
        flow = await env.client.start_workflow(
            HostedForecast.run, "Go.", id=queue, task_queue=queue,
        )
        assert await flow.result() == "Done."
        async with asyncio.timeout(10):
            while "closed" not in provider.programs[-1].seen:
                await asyncio.sleep(0.05)

    [program] = provider.programs
    settled = [entry for entry in program.seen if isinstance(entry, ToolResult)]
    assert program.seen.count("reply") == 2
    for one in (result("aside", "ran ls"), result("own", "ran ls"), result("theirs", "paris_042")):
        assert one in settled and one in published
    assert len(store.sessions["ada"]) == 4
    assert ledger.spent_usd["ada"] > 0


async def test_a_worker_that_shuts_down_leaves_its_program_to_the_next():
    provider = Hosting(replies=[calling(finding("theirs")), answering("Done.")])
    began, go_on = asyncio.Event(), asyncio.Event()

    @tool
    async def city_id(name: str) -> str:
        """Find a city's id once told to."""
        began.set()
        await go_on.wait()
        return "paris_042"

    store = MemoryStore()
    on_worker = hosted.model_copy(
        update={"provider": provider, "store": store, "tools": [city_id]},
    )
    plugin = OstroPlugin(agent=lambda name, given: on_worker)
    queue = f"ostro-{uuid.uuid4()}"

    async with await WorkflowEnvironment.start_time_skipping(plugins=[plugin]) as env:
        def worker() -> Worker:
            return Worker(
                env.client, task_queue=queue, workflows=[HostedForecast], max_cached_workflows=0,
            )

        async with asyncio.timeout(20):
            async with worker():
                flow = await env.client.start_workflow(
                    HostedForecast.run, "Go.", id=queue, task_queue=queue,
                )
                await began.wait()
            assert provider.programs[0].seen[-1] == "closed"
            go_on.set()
            async with worker():
                assert await flow.result() == "Done."

    first, second = provider.programs
    assert first.seen.count("reply") == second.seen.count("reply") == 1
    assert [message.role for message in store.sessions["ada"]] == [
        Role.USER, Role.ASSISTANT, Role.USER, Role.ASSISTANT,
    ]
