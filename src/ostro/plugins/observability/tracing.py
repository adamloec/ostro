"""Tracing — each run, model reply and tool call is an OpenTelemetry span.

Spans are named and described as OpenTelemetry's GenAI semantic conventions say, so a backend
that reads ``gen_ai.*`` attributes needs no mapping. Needs the ``ostro[opentelemetry]`` extra;
the application sets up the SDK and where spans are exported.
"""

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import replace
from importlib.metadata import version
from typing import Any, ClassVar
from urllib.parse import urlparse

from opentelemetry import propagate, trace
from opentelemetry.context import Context as TraceContext
from opentelemetry.trace import Span, SpanKind, StatusCode, TracerProvider
from pydantic import BaseModel, ConfigDict, Field

from ostro.agent import Run, RunEnded, RunStarted, StreamReply
from ostro.kernel import BasePlugin, Context
from ostro.messages import (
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
from ostro.providers import BaseProvider, Prompt
from ostro.tools import RunTool


class TracingConfig(BaseModel):
    """Where spans are made, and what they hold."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    tracer_provider: TracerProvider | None = Field(
        default=None,
        description="Makes the spans. None uses the global one, which OpenTelemetry's setup sets.",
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


class Tracing(BasePlugin[TracingConfig]):
    """Traces runs with OpenTelemetry.

    A run is an ``invoke_agent`` span under whatever span is current when it starts. Each model
    reply is a ``chat`` span under the run's, from the request to the reply's last chunk, and
    each tool call an ``execute_tool`` span, current while the tool runs, so spans the tool makes
    nest under it: another agent's run included. Spans carry the provider, the models, the
    settings, finish reasons and token usage, cache reads and writes included, and Ostro's cost
    as ``ostro.usage.cost_usd``; a reply that compacted the conversation has ``ostro.compacted``.
    A run or reply that fails records its error, and a tool call that fails sets its span's
    status to error. A run stopped early, its stream closed or its task cancelled, is no error.

    A reply's span is current while the reply is asked for. In a durable run, that is when
    its activity is scheduled, so the activity, and the provider's request in it, run under it;
    a tool call's activity likewise runs under the call's span. To trace a durable run, load it
    in the workflow's kernel beside ``Temporal``, give the client Temporal's
    ``OpenTelemetryPlugin``, and make spans with a provider from Temporal's
    ``create_tracer_provider``, which keeps spans made in a workflow from repeating when the
    workflow replays.

    Attributes:
        scope: The instrumentation scope spans are made under.
        release: Ostro's version, read once on import, never from inside a workflow.
        stopped: What ends a run early without failing it.
    """

    scope: ClassVar[str] = "ostro"
    release: ClassVar[str] = version("ostro")
    stopped: ClassVar[tuple[type[BaseException], ...]] = (GeneratorExit, asyncio.CancelledError)

    async def apply(self, ctx: Context, config: TracingConfig) -> None:
        """Trace every run, reply and tool call in the kernel."""
        provider = config.tracer_provider
        self.tracer = trace.get_tracer(self.scope, self.release, tracer_provider=provider)
        self.runs: dict[int, Span] = {}
        ctx.on(RunStarted, self.started)
        ctx.on(RunEnded, self.ended)
        ctx.on(StreamReply, self.reply)
        ctx.on(RunTool, self.tool)

    async def started(self, event: RunStarted) -> None:
        """Open the run's span."""
        agent = event.run.agent
        attributes: dict[str, Any] = {
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.agent.name": agent.name,
            "gen_ai.provider.name": agent.provider.name,
            "gen_ai.request.model": agent.provider.model,
        }
        if event.run.session is not None:
            attributes["gen_ai.conversation.id"] = event.run.session
        span = self.tracer.start_span(f"invoke_agent {agent.name}", attributes=attributes)
        self.runs[id(event.run)] = span

    async def ended(self, event: RunEnded) -> None:
        """Close the run's span, with what the run used and how it ended."""
        span = self.runs.pop(id(event.run), None)
        if span is None:
            return
        span.set_attributes(Tracing.used(event.run.usage))
        if event.error is not None and not isinstance(event.error, self.stopped):
            Tracing.failed(span, event.error)
        span.end()

    async def reply(
        self,
        event: StreamReply,
        proceed: Callable[[StreamReply], Awaitable[AsyncIterator[Chunk]]],
    ) -> AsyncIterator[Chunk]:
        """Open a span for the reply, current while it is asked for, and close it after it.

        The span's context goes along with the request, as ``traceparent``.
        """
        provider = event.run.agent.provider
        span = self.tracer.start_span(
            f"chat {provider.model}",
            context=self.under(event.run),
            kind=SpanKind.CLIENT,
            attributes=self.asked(event.prompt, provider),
        )
        if self.config.propagate:
            carrier: dict[str, str] = {}
            propagate.inject(carrier, context=trace.set_span_in_context(span))
            headers = {**event.prompt.headers, **carrier}
            event = replace(event, prompt=event.prompt.model_copy(update={"headers": headers}))
        try:
            with trace.use_span(span, record_exception=False, set_status_on_exception=False):
                chunks = await proceed(event)
        except BaseException as error:
            Tracing.failed(span, error)
            span.end()
            raise
        return self.watched(span, chunks, provider)

    async def watched(
        self, span: Span, chunks: AsyncIterator[Chunk], provider: BaseProvider,
    ) -> AsyncIterator[Chunk]:
        """Pass the reply's chunks on, then close its span with what the reply was."""
        folded = Message(role=Role.ASSISTANT)
        compacted = False
        try:
            async for chunk in chunks:
                compacted = compacted or isinstance(chunk.part, Compaction)
                if self.config.content:
                    folded.absorb(chunk)
                elif chunk.usage is not None or chunk.stop is not None or chunk.model:
                    folded.absorb(Chunk(usage=chunk.usage, stop=chunk.stop, model=chunk.model))
                yield chunk
        except BaseException as error:
            if not isinstance(error, self.stopped):
                Tracing.failed(span, error)
            raise
        finally:
            if folded.model:
                span.set_attribute("gen_ai.response.model", folded.model)
            if folded.stop is not None:
                span.set_attribute("gen_ai.response.finish_reasons", [folded.stop.value])
            charged = provider.charge(folded.usage)
            if charged is not None:
                span.set_attributes(Tracing.used(charged))
            if compacted:
                span.set_attribute("ostro.compacted", True)
            if self.config.content:
                span.set_attribute("gen_ai.output.messages", Tracing.described([folded]))
            span.end()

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
        if self.config.content:
            attributes["gen_ai.tool.call.arguments"] = call.arguments
        with self.tracer.start_as_current_span(
            f"execute_tool {call.name}", context=self.under(event.run), attributes=attributes,
        ) as span:
            result = await proceed(event)
            said = "".join(part.text for part in result.content if isinstance(part, Text))
            if result.is_error:
                span.set_status(StatusCode.ERROR, said)
                span.set_attribute("error.type", "tool_error")
            if self.config.content:
                span.set_attribute("gen_ai.tool.call.result", said)
        return result

    def under(self, run: Run[Any]) -> TraceContext | None:
        """Return the context that puts a span under ``run``'s, or None to use the current one."""
        span = self.runs.get(id(run))
        return trace.set_span_in_context(span) if span is not None else None

    def asked(self, prompt: Prompt, provider: BaseProvider) -> dict[str, Any]:
        """Return a reply span's attributes for the request: its model, settings and content."""
        attributes: dict[str, Any] = {
            "gen_ai.operation.name": "chat",
            "gen_ai.provider.name": provider.name,
            "gen_ai.request.model": provider.model,
            "gen_ai.output.type": "json" if prompt.output is not None else "text",
            "server.address": urlparse(provider.base_url).hostname or provider.base_url,
        }
        settings = {
            "gen_ai.request.max_tokens": prompt.max_tokens,
            "gen_ai.request.temperature": prompt.temperature,
            "gen_ai.request.top_p": prompt.top_p,
            "gen_ai.request.stop_sequences": prompt.stop_sequences or None,
            "ostro.request.effort": prompt.effort.value if prompt.effort else None,
        }
        attributes.update({key: value for key, value in settings.items() if value is not None})
        if self.config.content:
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
