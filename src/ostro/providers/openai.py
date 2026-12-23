"""OpenAI — the Responses API adapter over raw HTTP, and OpenAI's known models."""

import base64
import json
from collections.abc import AsyncGenerator
from typing import Any, ClassVar, Literal

from pydantic import Field

from ostro.core.messages import (
    Chunk,
    Compaction,
    File,
    Message,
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

type OpenAIModel = Literal[
    "chat-latest",
    "gpt-4.1",
    "gpt-4.1-2025-04-14",
    "gpt-4.1-mini",
    "gpt-4.1-mini-2025-04-14",
    "gpt-4o",
    "gpt-4o-2024-08-06",
    "gpt-4o-2024-11-20",
    "gpt-4o-mini",
    "gpt-4o-mini-2024-07-18",
    "gpt-5.1",
    "gpt-5.1-2025-11-13",
    "gpt-5.2",
    "gpt-5.2-2025-12-11",
    "gpt-5.2-pro",
    "gpt-5.2-pro-2025-12-11",
    "gpt-5.3-codex",
    "gpt-5.4",
    "gpt-5.4-2026-03-05",
    "gpt-5.4-mini",
    "gpt-5.4-mini-2026-03-17",
    "gpt-5.4-nano",
    "gpt-5.4-nano-2026-03-17",
    "gpt-5.4-pro",
    "gpt-5.4-pro-2026-03-05",
    "gpt-5.5",
    "gpt-5.5-2026-04-23",
    "gpt-5.5-pro",
    "gpt-5.5-pro-2026-04-23",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    "gpt-6-astra-healthcare",
    "gpt-6-luna",
    "gpt-6-luna-healthcare",
    "gpt-6-sol",
    "gpt-6.1-sol",
    "gpt-6.1-sol-healthcare",
    "gpt-6.1-terra",
    "gpt-6.1-terra-healthcare",
    "gpt-6.2-astra",
    "gpt-6.2-astra-healthcare",
    "gpt-6.2-sol",
    "gpt-6.2-sol-healthcare",
    "gpt-6.3-astra",
    "gpt-6.3-astra-healthcare",
]
"""Chat model ids the OpenAI API listed when ``scripts/model_lists.py`` last wrote this."""


class OpenAI(BaseAPI):
    """Streams replies from OpenAI's Responses API, statelessly.

    Nothing is stored on OpenAI's side: every request carries the whole conversation. Each
    output item a reply streams is kept whole in its part's ``provider_data["openai"]["item"]``
    and goes back unchanged, so encrypted reasoning carries over between turns. A reasoning item
    becomes a thinking part, holding its summary when ``show_thinking`` asks for one. System
    messages at the start become the ``instructions``, later ones ``developer`` messages. An
    output schema is held to strictly when every object in it is closed and requires all its
    fields; otherwise it guides the answer, and the agent validates it. Sampling goes only
    with a request that names no effort, since a reasoning model refuses the two together.
    Given ``compact_at_tokens``, the API compacts the conversation itself once the prompt
    passes it: the reply carries an opaque compaction item, kept and sent back like the rest.

    Attributes:
        capabilities: What it supports, with its reference model, gpt-5.4-nano. Stop sequences
            are not among them: the Responses API takes none.
        compaction_floor: The smallest compaction threshold the API takes.
        models: Each OpenAI model's price and window, as ``scripts/model_lists.py`` last wrote
            them.
        exhausted: The code of a 429 that means the account's quota is spent, not a rate limit.
    """

    capabilities: ClassVar[frozenset[Capability]] = frozenset(
        {
            Capability.STRUCTURED_OUTPUT,
            Capability.EFFORT,
            Capability.READABLE_THINKING,
            Capability.SAMPLING,
            Capability.PROMPT_CACHE,
            Capability.COMPACTION,
            Capability.EMBEDDING,
        },
    )
    compaction_floor: ClassVar[int] = 1_000
    models: ClassVar[dict[str, ModelInfo]] = ModelTable.of("openai")
    exhausted: ClassVar[frozenset[str]] = frozenset({"insufficient_quota"})

    name: str = Field(default="openai", description="The provider's name, as its errors report it.")
    model: OpenAIModel | str = Field(
        description="The model it asks for, such as gpt-5.4-nano. The known ones are offered as "
        "completions.",
    )
    api_key: str = Field(
        repr=False,
        exclude=True,
        description="The API key. Required, so a missing key fails. It never shows in repr or "
        "a dump.",
    )
    base_url: str = Field(default="https://api.openai.com/v1", description="The API's address.")

    async def stream(self, prompt: Prompt) -> AsyncGenerator[Chunk]:
        """Send ``prompt`` to ``/responses`` and yield the reply as it streams.

        Raises:
            ProviderError: The API answered with an error status after any retries, or the
                reply failed or broke off.
        """
        headers = {**prompt.headers, "authorization": f"Bearer {self.api_key}"}
        async with self.send("/responses", self.body(prompt), headers) as response:
            positions: dict[str, int] = {}
            async for _, data in server_events(response.aiter_text()):
                event = json.loads(data)
                for chunk in self.chunks(event, positions):
                    yield chunk

    def chunks(self, event: dict[str, Any], positions: dict[str, int]) -> list[Chunk]:
        """Return the chunks one streamed event adds, numbering new items in ``positions``.

        Raises:
            ProviderError: The event reports that the reply failed.
        """
        kind = event["type"]
        if kind == "response.created":
            return [Chunk(model=event["response"]["model"])]
        if kind == "response.output_item.added":
            item = event["item"]
            starts: dict[str, Text | Thinking | ToolCall | Compaction] = {
                "message": Text(),
                "reasoning": Thinking(),
                "function_call": ToolCall(id=item.get("call_id", ""), name=item.get("name", "")),
                "compaction": Compaction(),
            }
            if item["type"] not in starts:
                return []
            positions[item["id"]] = len(positions)
            return [Chunk(index=positions[item["id"]], part=starts[item["type"]])]
        if kind in (
            "response.output_text.delta",
            "response.refusal.delta",
            "response.function_call_arguments.delta",
            "response.reasoning_summary_text.delta",
        ) and event["item_id"] in positions:
            return [Chunk(index=positions[event["item_id"]], text=event["delta"])]
        if kind == "response.reasoning_summary_part.added" and event["summary_index"] > 0:
            return [Chunk(index=positions[event["item_id"]], text="\n\n")]
        if kind == "response.output_item.done" and event["item"]["id"] in positions:
            kept = {"openai": {"item": event["item"]}}
            return [Chunk(index=positions[event["item"]["id"]], provider_data=kept)]
        if kind in ("response.completed", "response.incomplete"):
            reply = event["response"]
            return [Chunk(usage=self.usage(reply["usage"]), stop=self.stop(reply))]
        if kind in ("response.failed", "error"):
            failure = event.get("response", {}).get("error") or event
            raise ProviderError(
                f"OpenAI broke off the reply: {failure.get('message')}",
                context={"provider": self.name, "error": failure.get("code")},
            )
        return []

    def body(self, prompt: Prompt) -> dict[str, Any]:
        """Return the Responses API request body for ``prompt``."""
        instructions: list[str] = []
        items: list[dict[str, Any]] = []
        for message in prompt.messages:
            if message.role is Role.SYSTEM and not items:
                instructions.append(message.text)
            else:
                items.extend(self.items(message))
        body: dict[str, Any] = {"model": self.model, "input": items, "stream": True, "store": False}
        if instructions:
            body["instructions"] = "\n\n".join(instructions)
        if prompt.tools:
            body["tools"] = [
                {
                    "type": "function",
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                    "strict": False,
                }
                for tool in prompt.tools
            ]
        if prompt.tools and not prompt.use_tools:
            body["tool_choice"] = "none"
        if prompt.max_tokens is not None:
            body["max_output_tokens"] = prompt.max_tokens
        reasoning: dict[str, Any] = {}
        if prompt.effort is not None:
            reasoning["effort"] = prompt.effort.value
        if prompt.show_thinking:
            reasoning["summary"] = "auto"
        if reasoning:
            body["reasoning"] = reasoning
        if prompt.output is not None:
            schema, strict = OpenAI.structured(prompt.output)
            shape = {"type": "json_schema", "name": "output", "schema": schema, "strict": strict}
            body["text"] = {"format": shape}
        if prompt.effort is None and prompt.temperature is not None:
            body["temperature"] = prompt.temperature
        if prompt.effort is None and prompt.top_p is not None:
            body["top_p"] = prompt.top_p
        if prompt.compact_at_tokens is not None:
            threshold = prompt.compact_at_tokens
            body["context_management"] = [{"type": "compaction", "compact_threshold": threshold}]
        return body

    def items(self, message: Message) -> list[dict[str, Any]]:
        """Return the input items one transcript message becomes.

        An assistant message sends back each item OpenAI streamed whole; text and tool calls from
        another provider become new items, and its thinking is left out. Any other message
        becomes one ``function_call_output`` per tool result, then one message of its text and
        files.
        """
        if message.role is Role.ASSISTANT:
            items: list[dict[str, Any]] = []
            for part in message.parts:
                kept = part.provider_data.get("openai", {}).get("item")
                if kept is not None:
                    items.append(kept)
                elif isinstance(part, Text):
                    said = [{"type": "output_text", "text": part.text}]
                    items.append({"type": "message", "role": "assistant", "content": said})
                elif isinstance(part, ToolCall):
                    items.append(
                        {
                            "type": "function_call",
                            "call_id": part.id,
                            "name": part.name,
                            "arguments": part.arguments or "{}",
                        },
                    )
            return items
        items = [
            {
                "type": "function_call_output",
                "call_id": part.call_id,
                "output": (
                    [OpenAI.content(item) for item in part.content]
                    if any(isinstance(item, File) for item in part.content)
                    else "".join(item.text for item in part.content if isinstance(item, Text))
                ),
            }
            for part in message.parts
            if isinstance(part, ToolResult)
        ]
        content = [
            OpenAI.content(part) for part in message.parts if isinstance(part, Text | File)
        ]
        if content:
            role = "developer" if message.role is Role.SYSTEM else "user"
            items.append({"role": role, "content": content})
        return items

    @staticmethod
    def content(part: Text | File) -> dict[str, Any]:
        """Return the input content for a text or file part."""
        if isinstance(part, Text):
            return {"type": "input_text", "text": part.text}
        if part.written is not None:
            return {"type": "input_text", "text": part.written}
        inline = base64.b64encode(part.data or b"").decode()
        address = part.url or f"data:{part.media_type};base64,{inline}"
        if part.media_type.startswith("image/"):
            return {"type": "input_image", "image_url": address}
        if part.url:
            return {"type": "input_file", "file_url": part.url}
        return {"type": "input_file", "filename": part.name or "file", "file_data": address}

    @staticmethod
    def structured(node: Any) -> tuple[Any, bool]:
        """Return ``node`` with every object closed, and whether OpenAI can hold to it strictly.

        Strict mode needs every object in the schema to require all of its properties.
        """
        if isinstance(node, list):
            pairs = [OpenAI.structured(item) for item in node]
            return [item for item, _ in pairs], all(strict for _, strict in pairs)
        if not isinstance(node, dict):
            return node, True
        pairs = {key: OpenAI.structured(value) for key, value in node.items()}
        closed = {key: pair[0] for key, pair in pairs.items()}
        strict = all(pair[1] for pair in pairs.values())
        if closed.get("type") == "object":
            closed.setdefault("additionalProperties", False)
            named = set(closed.get("properties", {}))
            strict = strict and set(closed.get("required", [])) == named
        return closed, strict

    @staticmethod
    def stop(reply: dict[str, Any]) -> StopReason:
        """Return why a finished reply stopped, from its status and output."""
        if reply.get("status") == "incomplete":
            reason = (reply.get("incomplete_details") or {}).get("reason")
            return StopReason.REFUSAL if reason == "content_filter" else StopReason.MAX_TOKENS
        output = reply.get("output") or []
        if any(item.get("type") == "function_call" for item in output):
            return StopReason.TOOL_CALLS
        parts = [part for item in output for part in item.get("content") or []]
        if any(part.get("type") == "refusal" for part in parts):
            return StopReason.REFUSAL
        return StopReason.END_TURN

    @staticmethod
    def usage(raw: dict[str, Any]) -> Usage:
        """Return the usage a Responses usage object reports.

        Input tokens include cached ones, so cache reads and writes are taken out of the input.
        """
        details = raw.get("input_tokens_details") or {}
        cached = details.get("cached_tokens") or 0
        written = details.get("cache_write_tokens") or 0
        return Usage(
            input_tokens=(raw.get("input_tokens") or 0) - cached - written,
            output_tokens=raw.get("output_tokens") or 0,
            cache_read_tokens=cached,
            cache_write_tokens=written,
        )
