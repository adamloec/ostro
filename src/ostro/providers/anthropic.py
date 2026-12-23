"""Anthropic — the Messages API adapter over raw HTTP, and the Claude models it knows."""

import base64
import json
from collections.abc import AsyncGenerator, AsyncIterable
from typing import Any, ClassVar, Literal

from pydantic import Field

from ostro.core.messages import (
    BasePart,
    Chunk,
    Compaction,
    File,
    Role,
    StopReason,
    Text,
    Thinking,
    ToolCall,
    ToolResult,
    Usage,
)
from ostro.core.prompt import Prompt
from ostro.core.provider import Capability, ModelInfo
from ostro.lib.exceptions import ProviderError
from ostro.lib.sse import server_events
from ostro.providers.api import BaseAPI
from ostro.providers.models import ModelTable

type AnthropicModel = Literal[
    "claude-fable-5",
    "claude-fable-5-1",
    "claude-fable-5-2",
    "claude-haiku-4-5-20251001",
    "claude-haiku-5-5",
    "claude-opus-4-5-20251101",
    "claude-opus-4-6",
    "claude-opus-4-7",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-opus-5-5",
    "claude-sonnet-4-6",
    "claude-sonnet-5",
    "claude-sonnet-5-5",
]
"""Model ids the Anthropic API listed when ``scripts/model_lists.py`` last wrote this."""


class Anthropic(BaseAPI):
    """Streams replies from the Anthropic Messages API.

    A thinking block keeps its signature, or a redacted block its data, in
    ``provider_data["anthropic"]``, so it goes back unchanged on the next request. A thinking
    part from another provider has neither and is left out. System messages at the start of the
    transcript become the ``system`` prompt; later ones stay in place as mid-conversation system
    messages. A cache point puts ``cache_control`` on the message's last block. Given
    ``compact_at_tokens``, the API compacts the conversation itself once the prompt passes it
    (beta ``compact-2026-01-12``): the reply opens with a compaction block, which goes back
    unchanged on later requests, and the reply's usage counts the compaction's tokens too.

    Attributes:
        version: The ``anthropic-version`` the requests are written against.
        unenforced: Schema limits structured outputs cannot enforce, left out of the schema
            sent; the agent still validates the answer against them.
        formats: The text formats structured outputs take; any other is left out likewise.
        stop_reasons: Each Anthropic stop reason and the stop reason it means here.
        models: Each Claude model's price and window, as ``scripts/model_lists.py`` last wrote
            them.
        capabilities: What it supports, with its reference model, claude-haiku-5-5. Sampling is
            not among them: the API version it writes against refuses it.
        compaction_floor: The smallest compaction threshold the API takes.
        compacting: The beta that native compaction needs.
    """

    capabilities: ClassVar[frozenset[Capability]] = frozenset(
        {
            Capability.STRUCTURED_OUTPUT,
            Capability.EFFORT,
            Capability.READABLE_THINKING,
            Capability.STOP_SEQUENCES,
            Capability.PROMPT_CACHE,
            Capability.COMPACTION,
        },
    )
    compaction_floor: ClassVar[int] = 50_000

    version: ClassVar[str] = "2026-10-21"
    compacting: ClassVar[str] = "compact-2026-01-12"
    unenforced: ClassVar[frozenset[str]] = frozenset(
        {
            "minimum",
            "maximum",
            "exclusiveMinimum",
            "exclusiveMaximum",
            "multipleOf",
            "minLength",
            "maxLength",
            "minItems",
            "maxItems",
            "uniqueItems",
            "prefixItems",
            "contains",
            "minContains",
            "maxContains",
            "unevaluatedItems",
            "minProperties",
            "maxProperties",
            "patternProperties",
            "propertyNames",
            "unevaluatedProperties",
            "dependentRequired",
            "dependentSchemas",
            "if",
            "then",
            "else",
            "not",
            "$comment",
        },
    )
    formats: ClassVar[frozenset[str]] = frozenset(
        {
            "date-time",
            "date",
            "time",
            "duration",
            "email",
            "hostname",
            "uri",
            "ipv4",
            "ipv6",
            "uuid",
        },
    )
    models: ClassVar[dict[str, ModelInfo]] = ModelTable.of("anthropic")
    stop_reasons: ClassVar[dict[str, StopReason]] = {
        "end_turn": StopReason.END_TURN,
        "pause_turn": StopReason.END_TURN,
        "tool_use": StopReason.TOOL_CALLS,
        "max_tokens": StopReason.MAX_TOKENS,
        "model_context_window_exceeded": StopReason.MAX_TOKENS,
        "stop_sequence": StopReason.STOP_SEQUENCE,
        "refusal": StopReason.REFUSAL,
    }

    name: str = Field(
        default="anthropic", description="The provider's name, as its errors report it.",
    )
    model: AnthropicModel | str = Field(
        description="The Claude model it asks for, such as claude-opus-5-5. Any id the API takes "
        "works; the known ones are offered as completions.",
    )
    api_key: str = Field(
        repr=False,
        exclude=True,
        description="The API key. Required, so a missing key fails. It never shows in repr or "
        "a dump.",
    )
    base_url: str = Field(default="https://api.anthropic.com", description="The API's address.")

    async def stream(self, prompt: Prompt) -> AsyncGenerator[Chunk]:
        """Send ``prompt`` to ``/v1/messages`` and yield the reply as it streams.

        Blocks this adapter does not model, such as server tool results, are skipped.

        Raises:
            ProviderError: The API answered with an error status after any retries, or sent
                an error event.
        """
        headers = {
            **prompt.headers, "x-api-key": self.api_key, "anthropic-version": self.version,
        }
        body = self.body(prompt)
        if "context_management" in body:
            headers["anthropic-beta"] = self.compacting
        async with self.send("/v1/messages", body, headers) as response:
            events = (json.loads(data) async for _, data in server_events(response.aiter_text()))
            async for chunk in self.chunks(events):
                yield chunk

    async def chunks(self, events: AsyncIterable[dict[str, Any]]) -> AsyncGenerator[Chunk]:
        """Translate the events one reply streams as, in the Messages API's form, into chunks.

        Raises:
            ProviderError: One of them is an error.
        """
        positions: dict[int, int] = {}
        usage = Usage()
        async for event in events:
            match event["type"]:
                case "message_start":
                    usage = self.usage(event["message"].get("usage", {}), usage)
                    yield Chunk(model=event["message"]["model"], usage=usage)
                case "content_block_start":
                    part = self.part(event["content_block"])
                    if part is not None:
                        positions[event["index"]] = len(positions)
                        yield Chunk(index=positions[event["index"]], part=part)
                case "content_block_delta" if event["index"] in positions:
                    yield self.delta(positions[event["index"]], event["delta"])
                case "message_delta":
                    usage = self.usage(event.get("usage") or {}, usage)
                    reason = event["delta"].get("stop_reason")
                    stop = reason and self.stop_reasons.get(reason, StopReason.END_TURN)
                    yield Chunk(usage=usage, stop=stop or None)
                case "error":
                    raise ProviderError(
                        f"Anthropic broke off the reply: {event['error'].get('message')}",
                        context={"provider": self.name, "error": event["error"].get("type")},
                    )

    @staticmethod
    def structured(node: Any) -> Any:
        """Return a JSON schema as structured outputs take it.

        Every object is closed with ``additionalProperties: false``, which structured outputs
        require, and what they refuse is left out: the rules in ``unenforced``, and a format not
        in ``formats``. ``oneOf`` becomes ``anyOf``. The run checks each answer against the whole
        schema, so an answer that breaks one of these goes back to the model.
        """
        if isinstance(node, list):
            return [Anthropic.structured(item) for item in node]
        if not isinstance(node, dict):
            return node
        shaped: dict[str, Any] = {}
        for key, value in node.items():
            if key in Anthropic.unenforced or (
                key == "format" and value not in Anthropic.formats
            ):
                continue
            if key == "oneOf":
                shaped["anyOf"] = Anthropic.structured(value)
            elif key in ("properties", "$defs"):
                shaped[key] = {name: Anthropic.structured(child) for name, child in value.items()}
            else:
                shaped[key] = Anthropic.structured(value)
        if shaped.get("type") == "object":
            shaped["additionalProperties"] = False
        return shaped

    def body(self, prompt: Prompt) -> dict[str, Any]:
        """Return the Messages API request body for ``prompt``."""
        system: list[dict[str, Any]] = []
        messages: list[dict[str, Any]] = []
        for message in prompt.messages:
            blocks = [block for part in message.parts if (block := self.block(part)) is not None]
            if message.cache_point and blocks:
                blocks[-1]["cache_control"] = {"type": "ephemeral"}
            if message.role is Role.SYSTEM and not messages:
                system.extend(blocks)
            else:
                messages.append({"role": message.role.value, "content": blocks})
        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": prompt.max_tokens or 64_000,
            "stream": True,
            "messages": messages,
        }
        if system:
            body["system"] = system
        if prompt.tools:
            body["tools"] = [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.parameters,
                    "eager_input_streaming": True,
                }
                for tool in prompt.tools
            ]
        if prompt.tools and not prompt.use_tools:
            body["tool_choice"] = {"type": "none"}
        config: dict[str, Any] = {}
        if prompt.effort is not None:
            config["effort"] = prompt.effort.value
        if prompt.output is not None:
            config["format"] = {"type": "json_schema", "schema": self.structured(prompt.output)}
        if config:
            body["output_config"] = config
        if prompt.show_thinking:
            body["thinking"] = {"type": "adaptive", "display": "summarized"}
        if prompt.stop_sequences:
            body["stop_sequences"] = prompt.stop_sequences
        if prompt.cache:
            body["cache_control"] = {"type": "ephemeral"}
        compacted = any(
            block["type"] == "compaction" for message in messages for block in message["content"]
        )
        if prompt.compact_at_tokens is not None or compacted:
            edit: dict[str, Any] = {"type": "compact_20260112"}
            if prompt.compact_at_tokens is not None:
                edit["trigger"] = {"type": "input_tokens", "value": prompt.compact_at_tokens}
            body["context_management"] = {"edits": [edit]}
        return body

    def block(self, part: BasePart) -> dict[str, Any] | None:
        """Return the content block for one message part, or None for a part it cannot carry."""
        match part:
            case Text():
                return {"type": "text", "text": part.text}
            case File(written=str(text)):
                return {"type": "text", "text": text}
            case File():
                source = (
                    {"type": "url", "url": part.url}
                    if part.data is None
                    else {
                        "type": "base64",
                        "media_type": part.media_type,
                        "data": base64.b64encode(part.data).decode(),
                    }
                )
                kind = "image" if part.media_type.startswith("image/") else "document"
                return {"type": kind, "source": source}
            case ToolCall():
                return {
                    "type": "tool_use",
                    "id": part.id,
                    "name": part.name,
                    "input": json.loads(part.arguments or "{}"),
                }
            case ToolResult():
                return {
                    "type": "tool_result",
                    "tool_use_id": part.call_id,
                    "content": [self.block(item) for item in part.content],
                    "is_error": part.is_error,
                }
            case Compaction():
                kept = part.provider_data.get("anthropic", {})
                if part.text or kept:
                    return {"type": "compaction", "content": part.text or None, **kept}
            case Thinking():
                kept = part.provider_data.get("anthropic", {})
                if "redacted" in kept:
                    return {"type": "redacted_thinking", "data": kept["redacted"]}
                if "signature" in kept:
                    return {
                        "type": "thinking", "thinking": part.text, "signature": kept["signature"],
                    }
        return None

    def part(self, block: dict[str, Any]) -> Text | Thinking | ToolCall | Compaction | None:
        """Return the message part a streamed content block starts, or None for one it skips."""
        match block["type"]:
            case "compaction":
                sealed = block.get("encrypted_content")
                return Compaction(
                    text=block.get("content") or "",
                    provider_data={"anthropic": {"encrypted_content": sealed}} if sealed else {},
                )
            case "text":
                return Text(text=block.get("text", ""))
            case "thinking":
                kept = {"signature": block["signature"]} if block.get("signature") else {}
                return Thinking(
                    text=block.get("thinking", ""),
                    provider_data={"anthropic": kept} if kept else {},
                )
            case "redacted_thinking":
                return Thinking(provider_data={"anthropic": {"redacted": block["data"]}})
            case "tool_use":
                return ToolCall(id=block["id"], name=block["name"])
        return None

    def delta(self, index: int, delta: dict[str, Any]) -> Chunk:
        """Return the chunk a streamed content delta adds to the part at ``index``."""
        match delta["type"]:
            case "text_delta":
                return Chunk(index=index, text=delta["text"])
            case "thinking_delta":
                return Chunk(index=index, text=delta["thinking"])
            case "input_json_delta":
                return Chunk(index=index, text=delta["partial_json"])
            case "signature_delta":
                signature = {"anthropic": {"signature": delta["signature"]}}
                return Chunk(index=index, provider_data=signature)
            case "compaction_delta":
                sealed = delta.get("encrypted_content")
                return Chunk(
                    index=index,
                    text=delta.get("content") or "",
                    provider_data={"anthropic": {"encrypted_content": sealed}} if sealed else {},
                )
        return Chunk(index=index)

    @staticmethod
    def usage(raw: dict[str, Any], previous: Usage) -> Usage:
        """Return ``previous`` updated with the token counts ``raw`` reports.

        When the reply compacted the conversation, ``raw`` counts each step in ``iterations``
        and only the last at its top level; every step is billed, so they are added up.
        """
        if raw.get("iterations"):
            steps = [Anthropic.usage(step, Usage()) for step in raw["iterations"]]
            return sum(steps[1:], steps[0])
        return Usage(
            input_tokens=raw.get("input_tokens") or previous.input_tokens,
            output_tokens=raw.get("output_tokens") or previous.output_tokens,
            cache_read_tokens=raw.get("cache_read_input_tokens") or previous.cache_read_tokens,
            cache_write_tokens=(
                raw.get("cache_creation_input_tokens") or previous.cache_write_tokens
            ),
        )
