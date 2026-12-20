"""Tracing: every run, model reply and tool call as an OpenTelemetry span.

    ANTHROPIC_API_KEY=... uv run examples/12_tracing.py

Load ``Tracing`` into the kernel, and each run is an ``invoke_agent`` span holding a ``chat``
span per reply and an ``execute_tool`` span per tool call, described as OpenTelemetry's GenAI
conventions say: models, settings, tokens, cost, finish reasons and errors. Ostro uses only the
OpenTelemetry API (``ostro[opentelemetry]``); the application sets up the SDK and its exporter.
This one prints a line per span as it ends; a real setup sends them to a backend with
``OTLPSpanExporter`` instead. ``TracingConfig(content=True)`` also records what was said.
"""

import asyncio
import os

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
    """Return one line for a finished span: its name, time, tokens and cost."""
    took = ((span.end_time or 0) - (span.start_time or 0)) / 1e6
    seen = span.attributes or {}
    tokens = seen.get("gen_ai.usage.input_tokens"), seen.get("gen_ai.usage.output_tokens")
    cost = seen.get("ostro.usage.cost_usd")
    used = f"  {tokens[0]} in / {tokens[1]} out" if tokens[0] is not None else ""
    spent = f"  ${cost:.5f}" if isinstance(cost, float) else ""
    return f"{span.name:<28} {took:8.1f} ms{used}{spent}\n"


async def main() -> None:
    """Trace a run that calls a tool twice."""
    spans = TracerProvider()
    spans.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter(formatter=line)))
    agent = Agent(
        name="forecaster",
        provider=Anthropic(model="claude-opus-5-5", api_key=os.environ["ANTHROPIC_API_KEY"]),
        tools=[forecast],
    )

    async with Kernel() as kernel:
        await kernel.load(Tracing, TracingConfig(tracer_provider=spans))
        run = await agent.run("Should I take an umbrella in Paris or in Oslo?", kernel=kernel)

    print(f"\n{run.text}")


if __name__ == "__main__":
    asyncio.run(main())
