"""Tracing: runs, replies and tool calls become OpenTelemetry spans under one another."""

import json
import uuid
from collections.abc import Sequence
from typing import Any

import pytest
from opentelemetry import metrics, trace
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanContext, StatusCode
from temporalio.contrib.opentelemetry import OpenTelemetryPlugin, create_tracer_provider
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker

from ostro import Agent, Message, ToolCall, Usage, tool
from ostro.plugins.durability.temporal import OstroPlugin
from ostro.plugins.observability import Tracing
from ostro.storage import MemoryStore
from ostro.testing import Scripted, answering, calling
from tests.plugins.durability.workflows import TracedForecast, weather


@tool
async def city_id(name: str) -> str:
    """Find a city's id."""
    if name == "Atlantis":
        raise ValueError("No city is named Atlantis.")
    return f"{name.lower()}_042"


class Watched(MemoryStore):
    """A store that notes the span current each time it loads or keeps messages."""

    current: list[int] = []

    async def load(self, session: str) -> list[Message]:
        self.current.append(trace.get_current_span().get_span_context().span_id)
        return await super().load(session)

    async def append(self, session: str, messages: Sequence[Message], at: int) -> None:
        self.current.append(trace.get_current_span().get_span_context().span_id)
        await super().append(session, messages, at)


@pytest.fixture
def exported() -> InMemorySpanExporter:
    return InMemorySpanExporter()


@pytest.fixture
def counted() -> InMemoryMetricReader:
    return InMemoryMetricReader()


@pytest.fixture
async def traced(kernel, exported, counted):
    """Return a function loading Tracing into the kernel, exporting to ``exported`` and
    ``counted``.
    """
    spans = TracerProvider()
    spans.add_span_processor(SimpleSpanProcessor(exported))
    meters = MeterProvider(metric_readers=[counted])

    async def load(content: bool = False) -> Tracing:
        return await kernel.load(
            Tracing(tracer_provider=spans, meter_provider=meters, content=content),
        )

    return load


@pytest.fixture(scope="module")
def replay_safe() -> InMemorySpanExporter:
    """Set Temporal's replay-safe tracer provider as the global one, exporting to memory."""
    exported = InMemorySpanExporter()
    provider = create_tracer_provider()
    provider.add_span_processor(SimpleSpanProcessor(exported))
    trace.set_tracer_provider(provider)
    return exported


@pytest.fixture(scope="module")
def counted_globally() -> InMemoryMetricReader:
    """Set a global meter provider that reads into memory."""
    counted = InMemoryMetricReader()
    metrics.set_meter_provider(MeterProvider(metric_readers=[counted]))
    return counted


def points(counted: InMemoryMetricReader, name: str) -> list[Any]:
    data = counted.get_metrics_data()
    every = [
        metric
        for resource in (data.resource_metrics if data else [])
        for scope in resource.scope_metrics
        for metric in scope.metrics
    ]
    return [point for metric in every if metric.name == name for point in metric.data.data_points]


def named(spans: tuple[ReadableSpan, ...], name: str) -> list[ReadableSpan]:
    return [span for span in spans if span.name == name]


def identity(span: ReadableSpan) -> SpanContext:
    assert span.context is not None
    return span.context


def under(span: ReadableSpan, parent: ReadableSpan) -> bool:
    return span.parent is not None and span.parent.span_id == identity(parent).span_id


def attribute(span: ReadableSpan, key: str) -> object:
    return (span.attributes or {})[key]


async def test_a_run_holds_its_replies_and_tool_calls(kernel, traced, exported):
    await traced()
    looking = ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')
    used = Usage(input_tokens=100, output_tokens=20, cache_read_tokens=50)
    provider = Scripted(replies=[calling(looking), answering("Sunny.", usage=used)])
    agent = Agent(name="weather", provider=provider, tools=[city_id])

    await agent.run("Is it sunny in Paris?", kernel=kernel)

    spans = exported.get_finished_spans()
    [run] = named(spans, "invoke_agent weather")
    replies = named(spans, "chat test")
    [looked] = named(spans, "execute_tool city_id")
    assert run.parent is None and len(replies) == 2
    assert all(under(span, run) for span in replies) and under(looked, run)
    assert attribute(run, "gen_ai.usage.input_tokens") == 150
    assert attribute(replies[1], "gen_ai.response.finish_reasons") == ("end_turn",)
    assert attribute(replies[1], "gen_ai.usage.cache_read.input_tokens") == 50
    assert attribute(looked, "gen_ai.tool.call.id") == "1"


async def test_each_reply_is_counted_by_its_time_tokens_and_cost(
    kernel, traced, exported, counted,
):
    await traced()
    looking = ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')
    used = Usage(input_tokens=100, output_tokens=20, cache_read_tokens=50, cost_usd=0.25)
    provider = Scripted(replies=[calling(looking), answering("Sunny.", usage=used)])
    agent = Agent(name="weather", provider=provider, tools=[city_id])

    await agent.run("Is it sunny in Paris?", kernel=kernel)

    [timed] = points(counted, "gen_ai.client.inference.duration")
    [first] = points(counted, "gen_ai.client.inference.time_to_first_chunk")
    [inputs] = points(counted, "gen_ai.client.inference.operation.input_tokens")
    [outputs] = points(counted, "gen_ai.client.inference.operation.output_tokens")
    [cost] = points(counted, "ostro.client.inference.cost")
    assert timed.count == first.count == inputs.count == outputs.count == 2
    assert (inputs.sum, outputs.sum, cost.value) == (150, 20, 0.25)
    assert dict(timed.attributes) == {
        "gen_ai.operation.name": "chat",
        "gen_ai.provider.name": "scripted",
        "gen_ai.request.model": "test",
        "gen_ai.response.model": "test",
        "gen_ai.agent.name": "weather",
    }
    for reply in named(exported.get_finished_spans(), "chat test"):
        waited = attribute(reply, "gen_ai.response.time_to_first_chunk")
        assert isinstance(waited, float) and 0 < waited < 1


@pytest.mark.parametrize(
    ("address", "server"),
    [
        ("https://api.test/v1", ("api.test", 443)),
        ("http://localhost:11434/v1", ("localhost", 11434)),
        (None, (None, None)),
    ],
)
async def test_a_reply_names_the_server_only_when_its_provider_asks_one(
    kernel, traced, exported, address, server,
):
    class Placed(Scripted):
        """A scripted provider that says where it is."""

        @property
        def address(self) -> str | None:
            return address

    await traced()

    await Agent(provider=Placed(replies=[answering("Hello.")])).run("Hi.", kernel=kernel)

    [reply] = named(exported.get_finished_spans(), "chat test")
    assert reply.attributes is not None
    assert (
        reply.attributes.get("server.address"), reply.attributes.get("server.port"),
    ) == server


async def test_a_run_starts_and_keeps_its_messages_under_its_span(kernel, traced, exported):
    await traced()
    store = Watched()
    agent = Agent(name="weather", provider=Scripted(replies=[answering("Sunny.")]), store=store)

    await agent.run("Is it sunny?", session="ada", kernel=kernel)

    [run] = named(exported.get_finished_spans(), "invoke_agent weather")
    assert store.current == [identity(run).span_id] * 3


async def test_what_was_said_is_recorded_only_when_asked(kernel, traced, exported):
    looking = ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')

    async def ask(plugin: Tracing) -> tuple[ReadableSpan, ...]:
        exported.clear()
        replies = [calling(looking), answering("Sunny.")]
        agent = Agent(provider=Scripted(replies=replies), instructions="Be brief.", tools=[city_id])
        await agent.run("Is it sunny in Paris?", kernel=kernel)
        await kernel.unload(plugin)
        return exported.get_finished_spans()

    quiet = await ask(await traced())
    spoken = await ask(await traced(content=True))

    assert not any("gen_ai.input.messages" in (span.attributes or {}) for span in quiet)
    [first, _] = named(spoken, "chat test")
    [looked] = named(spoken, "execute_tool city_id")
    asked = json.loads(str(attribute(first, "gen_ai.input.messages")))
    said = [{"type": "text", "content": "Is it sunny in Paris?"}]
    assert asked == [{"role": "user", "parts": said}]
    instructions = json.loads(str(attribute(first, "gen_ai.system_instructions")))
    assert instructions == [{"type": "text", "content": "Be brief."}]
    assert attribute(looked, "gen_ai.tool.call.result") == "paris_042"


async def test_a_failed_call_and_a_failed_run_are_errors(kernel, traced, exported, counted):
    await traced()
    sinking = ToolCall(id="1", name="city_id", arguments='{"name": "Atlantis"}')
    agent = Agent(provider=Scripted(replies=[calling(sinking)]), tools=[city_id])

    with pytest.raises(IndexError):
        await agent.run("Find Atlantis.", kernel=kernel)

    spans = exported.get_finished_spans()
    [looked] = named(spans, "execute_tool city_id")
    [run] = named(spans, "invoke_agent agent")
    assert looked.status.status_code is StatusCode.ERROR
    assert run.status.status_code is StatusCode.ERROR
    assert attribute(run, "error.type") == "IndexError"
    timed = points(counted, "gen_ai.client.inference.duration")
    assert sorted(point.attributes.get("error.type", "") for point in timed) == ["", "IndexError"]


async def test_each_request_carries_its_reply_span_as_traceparent(kernel, traced, exported):
    await traced()
    provider = Scripted(replies=[answering("Hi.")])

    await Agent(provider=provider).run("Hi.", kernel=kernel)

    [reply] = named(exported.get_finished_spans(), "chat test")
    parent = provider.prompts[0].headers["traceparent"]
    sent = identity(reply)
    assert parent == f"00-{sent.trace_id:032x}-{sent.span_id:016x}-{sent.trace_flags:02x}"


async def test_an_agent_run_inside_a_tool_nests_under_the_call(kernel, traced, exported):
    await traced()
    helper = Agent(name="helper", provider=Scripted(replies=[answering("paris_042")]))

    @tool
    async def ask_helper(question: str) -> str:
        """Ask the helper agent."""
        return (await helper.run(question, kernel=kernel)).text

    asking = ToolCall(id="1", name="ask_helper", arguments='{"question": "Paris?"}')
    replies = [calling(asking), answering("Found it.")]
    lead = Agent(name="lead", provider=Scripted(replies=replies), tools=[ask_helper])

    await lead.run("Find Paris.", kernel=kernel)

    spans = exported.get_finished_spans()
    [called] = named(spans, "execute_tool ask_helper")
    [helping] = named(spans, "invoke_agent helper")
    assert under(helping, called)


async def test_a_durable_run_is_traced_and_counted_once_however_often_it_replays(
    replay_safe, counted_globally,
):
    looking = ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')
    provider = Scripted(replies=[calling(looking), answering("Paris is paris_042.")])
    on_worker = weather.model_copy(update={"provider": provider, "store": MemoryStore()})
    spanning = OpenTelemetryPlugin(add_temporal_spans=True)
    plugins = [OstroPlugin(agent=lambda name, given: on_worker), spanning]
    queue = f"ostro-{uuid.uuid4()}"

    async with (
        await WorkflowEnvironment.start_time_skipping(plugins=plugins) as env,
        Worker(env.client, task_queue=queue, workflows=[TracedForecast], max_cached_workflows=0),
    ):
        await env.client.execute_workflow(
            TracedForecast.run, "Find Paris.", id=queue, task_queue=queue,
        )

    spans = replay_safe.get_finished_spans()
    [run] = named(spans, "invoke_agent weather")
    replies = named(spans, "chat test")
    [looked] = named(spans, "execute_tool city_id")
    [offer] = named(spans, "StartActivity:ostro.offer")
    assert len(replies) == 2 and not named(spans, "StartActivity:ostro.append")
    assert all(under(span, run) for span in [*replies, looked, offer])
    assert not any("gen_ai.response.time_to_first_chunk" in (s.attributes or {}) for s in replies)
    [timed] = points(counted_globally, "gen_ai.client.inference.duration")
    assert timed.count == 2
    assert not points(counted_globally, "gen_ai.client.inference.time_to_first_chunk")
    sent = [prompt.headers["traceparent"].split("-")[2] for prompt in provider.prompts]
    assert sent == [f"{identity(span).span_id:016x}" for span in replies]
