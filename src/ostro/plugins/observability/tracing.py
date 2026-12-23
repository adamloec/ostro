"""Tracing — each run, model reply and tool call is an OpenTelemetry span, and replies are counted.

Spans and metrics are named and described as OpenTelemetry's GenAI semantic conventions say, so
a backend that reads ``gen_ai.*`` names needs no mapping. Needs the ``ostro[opentelemetry]``
extra; the application sets up the SDK and where spans and metrics are exported.
"""

import json
import time
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import replace
from importlib.metadata import version
from typing import Any, ClassVar
from urllib.parse import urlparse

from opentelemetry import metrics, propagate, trace
from opentelemetry.context import Context as TraceContext
from opentelemetry.metrics import Counter, Histogram, MeterProvider
from opentelemetry.trace import Span, SpanKind, StatusCode, Tracer, TracerProvider
from pydantic import Field, PrivateAttr

from ostro.core.events import KeepMessages, RunEnded, RunTool, StartRun, StreamReply
from ostro.core.kernel import BasePlugin, Context
from ostro.core.messages import (
    Chunk,
    Compaction,
    File,
    Message,
    Role,
    Text,
    Thinking,
    ToolCall,
    ToolResult,
    Usage,
)
from ostro.core.prompt import Prompt
from ostro.core.run import Run


class Tracing(BasePlugin):
    """Traces runs with OpenTelemetry, and counts each model reply.

    A run is an ``invoke_agent`` span under whatever span is current when it starts, current
    while the run starts and while it keeps messages, so what those steps do nests under it.
    Each model reply is a ``chat`` span under the run's, from the request to the reply's last
    chunk, and each tool call an ``execute_tool`` span, current while the tool runs, so spans the
    tool makes nest under it: another agent's run included. Spans carry the provider, the
    models, the settings, finish reasons and token usage, cache reads and writes included, and
    Ostro's cost as ``ostro.usage.cost_usd``; a reply that compacted the conversation has
    ``ostro.compacted``, and a streamed one ``gen_ai.response.time_to_first_chunk``. A run or
    reply that fails records its error, and a tool call that fails sets its span's status to
    error. A run ended by anything but an ``Exception``, such as its stream closing, its task's
    cancelling or its workflow's continuing as new, is no error.

    Each reply is also counted, in the conventions' metrics: ``gen_ai.client.inference.duration``,
    ``gen_ai.client.inference.time_to_first_chunk`` for a streamed reply, and
    ``gen_ai.client.inference.operation.input_tokens`` and ``.output_tokens``. Its cost adds to
    ``ostro.client.inference.cost``, in US dollars.

    A reply's span is current while the reply is asked for. In a durable run, that is when
    its activity is scheduled, so the activity, and the provider's request in it, run under it;
    a tool call's activity likewise runs under the call's span, and the run's own steps under the
    run's. A durable reply arrives whole, so it has no time to its first chunk; it is timed on
    the workflow's clock, and counted once, not again when the workflow replays. To trace a
    durable run, load it in the workflow's kernel beside ``Temporal``, give the client Temporal's
    ``OpenTelemetryPlugin``, and make spans with a provider from Temporal's
    ``create_tracer_provider``, which keeps spans made in a workflow from repeating when the
    workflow replays.

    Attributes:
        scope: The instrumentation scope spans and metrics are made under.
        release: Ostro's version, read once on import, never from inside a workflow.
        seconds: The buckets the conventions advise for timings, in seconds.
        tokens: The buckets the conventions advise for token counts.
    """

    scope: ClassVar[str] = "ostro"
    release: ClassVar[str] = version("ostro")
    seconds: ClassVar[tuple[float, ...]] = (
        0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60,
    )
    tokens: ClassVar[tuple[float, ...]] = tuple(4**power for power in range(14))

    tracer_provider: TracerProvider | None = Field(
        default=None,
        description="Makes the spans. None uses the global one, which OpenTelemetry's setup sets.",
    )
    meter_provider: MeterProvider | None = Field(
        default=None,
        description="Makes the metrics. None uses the global one, which OpenTelemetry's setup "
        "sets.",
    )
    content: bool = Field(
        default=False,
        description="Record what each model was sent and wrote, and each tool call's arguments "
        "and result. Off, spans hold names, models, settings, timing, tokens and cost only.",
    )
    propagate: bool = Field(
        default=True,
        description="Send each reply span's context with its request, as W3C traceparent, so a "
        "provider that traces on its own side, as Anthropic can, nests its spans under it.",
    )

    _tracer: Tracer = PrivateAttr()
    _durations: Histogram = PrivateAttr()
    _first_chunks: Histogram = PrivateAttr()
    _inputs: Histogram = PrivateAttr()
    _outputs: Histogram = PrivateAttr()
    _costs: Counter = PrivateAttr()
    _runs: dict[int, Span] = PrivateAttr()

    async def apply(self, ctx: Context) -> None:
        """Trace every run, reply and tool call in the kernel, and count every reply."""
        provider = self.tracer_provider
        self._tracer = trace.get_tracer(self.scope, self.release, tracer_provider=provider)
        meter = metrics.get_meter(self.scope, self.release, meter_provider=self.meter_provider)
        self._durations = meter.create_histogram(
            "gen_ai.client.inference.duration", "s", "How long each model reply took.",
            explicit_bucket_boundaries_advisory=self.seconds,
        )
        self._first_chunks = meter.create_histogram(
            "gen_ai.client.inference.time_to_first_chunk", "s",
            "How long each streamed reply took to its first chunk of output.",
            explicit_bucket_boundaries_advisory=self.seconds,
        )
        self._inputs = meter.create_histogram(
            "gen_ai.client.inference.operation.input_tokens", "{token}",
            "The input tokens of each model reply, cached ones included.",
            explicit_bucket_boundaries_advisory=self.tokens,
        )
        self._outputs = meter.create_histogram(
            "gen_ai.client.inference.operation.output_tokens", "{token}",
            "The output tokens of each model reply, reasoning included.",
            explicit_bucket_boundaries_advisory=self.tokens,
        )
        self._costs = meter.create_counter(
            "ostro.client.inference.cost", "{USD}", "What model replies cost, in US dollars.",
        )
        self._runs = {}
        ctx.on(StartRun, self.started)
        ctx.on(KeepMessages, self.kept)
        ctx.on(RunEnded, self.ended)
        ctx.on(StreamReply, self.reply)
        ctx.on(RunTool, self.tool)

    async def started(
        self, event: StartRun, proceed: Callable[[StartRun], Awaitable[None]],
    ) -> None:
        """Open the run's span, and start the run with it current."""
        agent = event.run.agent
        attributes: dict[str, Any] = {
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.agent.name": agent.name,
            "gen_ai.provider.name": agent.provider.name,
            "gen_ai.request.model": agent.provider.model,
        }
        if event.run.session is not None:
            attributes["gen_ai.conversation.id"] = event.run.session
        span = self._tracer.start_span(f"invoke_agent {agent.name}", attributes=attributes)
        self._runs[id(event.run)] = span
        with self.current(event.run):
            await proceed(event)

    async def kept(
        self, event: KeepMessages, proceed: Callable[[KeepMessages], Awaitable[None]],
    ) -> None:
        """Keep the messages with the run's span current."""
        with self.current(event.run):
            await proceed(event)

    async def ended(self, event: RunEnded) -> None:
        """Close the run's span, with what the run used and how it ended."""
        span = self._runs.pop(id(event.run), None)
        if span is None:
            return
        span.set_attributes(Tracing.used(event.run.usage))
        if isinstance(event.error, Exception):
            Tracing.failed(span, event.error)
        span.end()

    async def reply(
        self,
        event: StreamReply,
        proceed: Callable[[StreamReply], Awaitable[AsyncGenerator[Chunk]]],
    ) -> AsyncGenerator[Chunk]:
        """Open a span for the reply, current while it is asked for, and close it after it.

        The span's context goes along with the request, as ``traceparent``.
        """
        began = Tracing.clock(event.run)
        span = self._tracer.start_span(
            f"chat {event.run.agent.provider.model}",
            context=self.under(event.run),
            kind=SpanKind.CLIENT,
            attributes=self.asked(event.prompt, event.run),
        )
        if self.propagate:
            carrier: dict[str, str] = {}
            propagate.inject(carrier, context=trace.set_span_in_context(span))
            headers = {**event.prompt.headers, **carrier}
            event = replace(event, prompt=event.prompt.model_copy(update={"headers": headers}))
        try:
            with trace.use_span(span, record_exception=False, set_status_on_exception=False):
                chunks = await proceed(event)
        except BaseException as error:
            self.finished(span, event.run, began, Message(role=Role.ASSISTANT), error)
            raise
        return self.watched(span, chunks, event.run, began)

    async def watched(
        self, span: Span, chunks: AsyncGenerator[Chunk], run: Run[Any], began: float,
    ) -> AsyncGenerator[Chunk]:
        """Pass the reply's chunks on, timing the first that carries output, then close its span.

        A chunk carries output when it adds text, reasoning or a summary, or starts a tool call.
        """
        folded = Message(role=Role.ASSISTANT)
        failure: BaseException | None = None
        timed = run.durability is not None
        try:
            async for chunk in chunks:
                part = chunk.part
                said = isinstance(part, Text | Thinking | Compaction) and bool(part.text)
                if not timed and (chunk.text or said or isinstance(part, ToolCall)):
                    timed = True
                    waited = Tracing.clock(run) - began
                    span.set_attribute("gen_ai.response.time_to_first_chunk", waited)
                    self._first_chunks.record(waited, self.measured(run))
                if isinstance(part, Compaction):
                    span.set_attribute("ostro.compacted", True)
                if self.content:
                    folded.absorb(chunk)
                elif chunk.usage is not None or chunk.stop is not None or chunk.model:
                    folded.absorb(Chunk(usage=chunk.usage, stop=chunk.stop, model=chunk.model))
                yield chunk
        except BaseException as error:
            failure = error
            raise
        finally:
            self.finished(span, run, began, folded, failure)

    def finished(
        self,
        span: Span,
        run: Run[Any],
        began: float,
        folded: Message,
        error: BaseException | None,
    ) -> None:
        """Close a reply's span with what the reply was, and count the reply.

        A reply a durable run's replay redoes is not counted again. One ended by anything but an
        ``Exception`` is no error.
        """
        charged = run.agent.provider.charge(folded.usage)
        spent = Tracing.used(charged) if charged is not None else {}
        counted = self.measured(run)
        if folded.model:
            span.set_attribute("gen_ai.response.model", folded.model)
            counted["gen_ai.response.model"] = folded.model
        if folded.stop is not None:
            span.set_attribute("gen_ai.response.finish_reasons", [folded.stop.value])
        span.set_attributes(spent)
        if self.content:
            span.set_attribute("gen_ai.output.messages", Tracing.described([folded]))
        if isinstance(error, Exception):
            Tracing.failed(span, error)
            counted["error.type"] = type(error).__qualname__
        span.end()
        if run.durability is not None and run.durability.replaying:
            return
        self._durations.record(Tracing.clock(run) - began, counted)
        self._inputs.record(spent.get("gen_ai.usage.input_tokens", 0), counted)
        self._outputs.record(spent.get("gen_ai.usage.output_tokens", 0), counted)
        if charged is not None and charged.cost_usd is not None:
            self._costs.add(charged.cost_usd, counted)

    async def tool(
        self, event: RunTool, proceed: Callable[[RunTool], Awaitable[ToolResult]],
    ) -> ToolResult:
        """Run the call inside its span, and mark the span when the call fails."""
        call = event.call
        attributes: dict[str, Any] = {
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": call.name,
            "gen_ai.tool.call.id": call.id,
            "gen_ai.tool.type": "function",
        }
        if event.tool is not None:
            attributes["gen_ai.tool.description"] = event.tool.description
        if self.content:
            attributes["gen_ai.tool.call.arguments"] = call.arguments
        with self._tracer.start_as_current_span(
            f"execute_tool {call.name}", context=self.under(event.run), attributes=attributes,
        ) as span:
            result = await proceed(event)
            said = "".join(part.text for part in result.content if isinstance(part, Text))
            if result.is_error:
                span.set_status(StatusCode.ERROR, said)
                span.set_attribute("error.type", "tool_error")
            if self.content:
                span.set_attribute("gen_ai.tool.call.result", said)
        return result

    def under(self, run: Run[Any]) -> TraceContext | None:
        """Return the context that puts a span under ``run``'s, or None to use the current one."""
        span = self._runs.get(id(run))
        return trace.set_span_in_context(span) if span is not None else None

    def current(self, run: Run[Any]) -> AbstractContextManager[Any]:
        """Return what makes ``run``'s span current, or does nothing when it has none."""
        span = self._runs.get(id(run))
        if span is None:
            return nullcontext()
        return trace.use_span(span, record_exception=False, set_status_on_exception=False)

    def measured(self, run: Run[Any]) -> dict[str, Any]:
        """Return the attributes a reply in ``run`` is counted by.

        They name the operation, the provider, the model, the agent, and the server when the
        provider asks one.
        """
        provider = run.agent.provider
        attributes: dict[str, Any] = {
            "gen_ai.operation.name": "chat",
            "gen_ai.provider.name": provider.name,
            "gen_ai.request.model": provider.model,
            "gen_ai.agent.name": run.agent.name,
        }
        if provider.address is not None:
            url = urlparse(provider.address)
            attributes["server.address"] = url.hostname or provider.address
            attributes["server.port"] = url.port or (443 if url.scheme == "https" else 80)
        return attributes

    def asked(self, prompt: Prompt, run: Run[Any]) -> dict[str, Any]:
        """Return a reply span's attributes for the request.

        They are what the reply is counted by, the request's settings, and its content.
        """
        attributes = self.measured(run)
        attributes["gen_ai.output.type"] = "json" if prompt.output is not None else "text"
        settings = {
            "gen_ai.request.max_tokens": prompt.max_tokens,
            "gen_ai.request.temperature": prompt.temperature,
            "gen_ai.request.top_p": prompt.top_p,
            "gen_ai.request.stop_sequences": prompt.stop_sequences or None,
            "ostro.request.effort": prompt.effort.value if prompt.effort else None,
        }
        attributes.update({key: value for key, value in settings.items() if value is not None})
        if self.content:
            lead = 0
            while lead < len(prompt.messages) and prompt.messages[lead].role is Role.SYSTEM:
                lead += 1
            instructions = [part for message in prompt.messages[:lead] for part in message.parts]
            attributes["gen_ai.system_instructions"] = json.dumps(
                [Tracing.part(part) for part in instructions],
            )
            attributes["gen_ai.input.messages"] = Tracing.described(prompt.messages[lead:])
        return attributes

    @staticmethod
    def clock(run: Run[Any]) -> float:
        """Return the time in seconds for timing a step of ``run``: a durable run's own clock."""
        return run.durability.now() if run.durability is not None else time.perf_counter()

    @staticmethod
    def used(usage: Usage) -> dict[str, Any]:
        """Return the token usage attributes for ``usage``, and its cost when it has one.

        The input count includes the tokens read from and written to the cache, as the
        conventions count it.
        """
        attributes: dict[str, Any] = {
            "gen_ai.usage.input_tokens": (
                usage.input_tokens + usage.cache_read_tokens + usage.cache_write_tokens
            ),
            "gen_ai.usage.output_tokens": usage.output_tokens,
        }
        if usage.cache_read_tokens:
            attributes["gen_ai.usage.cache_read.input_tokens"] = usage.cache_read_tokens
        if usage.cache_write_tokens:
            attributes["gen_ai.usage.cache_write.input_tokens"] = usage.cache_write_tokens
        if usage.cost_usd is not None:
            attributes["ostro.usage.cost_usd"] = usage.cost_usd
        return attributes

    @staticmethod
    def failed(span: Span, error: BaseException) -> None:
        """Record on ``span`` that its operation failed with ``error``."""
        span.record_exception(error)
        span.set_status(StatusCode.ERROR, str(error))
        span.set_attribute("error.type", type(error).__qualname__)

    @staticmethod
    def described(messages: list[Message]) -> str:
        """Return messages as the conventions' JSON: a role and parts for each.

        A message of tool results has the role ``tool``.
        """
        return json.dumps(
            [
                {
                    "role": (
                        "tool"
                        if message.parts and all(isinstance(p, ToolResult) for p in message.parts)
                        else message.role.value
                    ),
                    "parts": [Tracing.part(part) for part in message.parts],
                }
                for message in messages
            ],
        )

    @staticmethod
    def part(part: Text | File | ToolCall | ToolResult | Thinking | Compaction) -> dict[str, Any]:
        """Return one part as the conventions describe it. A file is described, never sent."""
        match part:
            case Text():
                return {"type": "text", "content": part.text}
            case Thinking():
                return {"type": "reasoning", "content": part.text}
            case ToolCall():
                return {
                    "type": "tool_call", "id": part.id, "name": part.name,
                    "arguments": part.arguments,
                }
            case ToolResult():
                said = "".join(item.text for item in part.content if isinstance(item, Text))
                return {"type": "tool_call_response", "id": part.call_id, "response": said}
            case File():
                return {"type": "uri" if part.url else "blob", "mime_type": part.media_type}
            case Compaction():
                return {"type": "compaction", "content": part.text}
