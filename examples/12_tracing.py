"""Tracing: every run, model reply and tool call as an OpenTelemetry span, and every reply counted.

    ANTHROPIC_API_KEY=... uv run examples/12_tracing.py

Load ``Tracing`` into the kernel, and each run is an ``invoke_agent`` span holding a ``chat``
span per reply and an ``execute_tool`` span per tool call, described as OpenTelemetry's GenAI
conventions say: models, settings, tokens, cost, finish reasons, errors, and how long each reply
took to its first chunk. Each reply is also counted in the conventions' metrics: its duration,
time to first chunk and tokens, and its cost in ``ostro.client.inference.cost``. Ostro uses only
the OpenTelemetry API (``ostro[opentelemetry]``); the application sets up the SDK and its
exporters. This one prints a line per span as it ends, and the metrics' totals at the end; a
real setup sends both to a backend with ``OTLPSpanExporter`` and ``OTLPMetricExporter``
instead. ``TracingConfig(content=True)`` also records what was said.
"""

import asyncio
import os
from typing import Any

from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor

from ostro import Agent, tool
from ostro.kernel import Kernel
from ostro.plugins.observability import Tracing, TracingConfig
from ostro.providers import Anthropic


@tool
async def forecast(city: str) -> str:
    """Get today's forecast for a city. Temperatures are Celsius."""
    return {"paris": "18 and sunny", "oslo": "3 and rain"}.get(city.lower(), "no forecast")


def line(span: ReadableSpan) -> str:
    """Return one line for a finished span: its name, time, first chunk, tokens and cost."""
    took = ((span.end_time or 0) - (span.start_time or 0)) / 1e6
    seen = span.attributes or {}
    tokens = seen.get("gen_ai.usage.input_tokens"), seen.get("gen_ai.usage.output_tokens")
    first = seen.get("gen_ai.response.time_to_first_chunk")
    cost = seen.get("ostro.usage.cost_usd")
    waited = f"  first chunk {first * 1000:.0f} ms" if isinstance(first, float) else ""
    used = f"  {tokens[0]} in / {tokens[1]} out" if tokens[0] is not None else ""
    spent = f"  ${cost:.5f}" if isinstance(cost, float) else ""
    return f"{span.name:<28} {took:8.1f} ms{waited}{used}{spent}\n"


def counted(reader: InMemoryMetricReader) -> dict[str, Any]:
    """Return each metric's point by name: every reply here shares one set of attributes."""
    data = reader.get_metrics_data()
    every = [
        metric
        for resource in (data.resource_metrics if data else [])
        for scope in resource.scope_metrics
        for metric in scope.metrics
    ]
    return {metric.name: metric.data.data_points[0] for metric in every}


async def main() -> None:
    """Trace a run that calls a tool twice, then print what the metrics counted."""
    spans = TracerProvider()
    spans.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter(formatter=line)))
    reader = InMemoryMetricReader()
    agent = Agent(
        name="forecaster",
        provider=Anthropic(model="claude-opus-5-5", api_key=os.environ["ANTHROPIC_API_KEY"]),
        tools=[forecast],
    )

    async with Kernel() as kernel:
        config = TracingConfig(
            tracer_provider=spans, meter_provider=MeterProvider(metric_readers=[reader]),
        )
        await kernel.load(Tracing, config)
        run = await agent.run("Should I take an umbrella in Paris or in Oslo?", kernel=kernel)

    print(f"\n{run.text}\n")
    points = counted(reader)
    replies = points["gen_ai.client.inference.duration"]
    first = points["gen_ai.client.inference.time_to_first_chunk"]
    cost = points["ostro.client.inference.cost"]
    print(f"{replies.count} replies in {replies.sum:.2f} s, ", end="")
    print(f"first chunk after {first.sum / first.count * 1000:.0f} ms on average, ", end="")
    print(f"${cost.value:.5f}")


if __name__ == "__main__":
    asyncio.run(main())
