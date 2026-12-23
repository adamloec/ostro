"""OpenAI Chat — the Chat Completions adapter over raw HTTP, for OpenAI-compatible servers."""

import base64
import json
from collections.abc import AsyncGenerator
from typing import Any, ClassVar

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
from ostro.providers.apis.base import BaseAPI
from ostro.providers.apis.models import ModelTable
from ostro.providers.apis.openai import OpenAIModel


class OpenAIChat(BaseAPI):
    """Streams replies from an OpenAI-compatible Chat Completions API.

    That is a local server such as Ollama, vLLM, llama.cpp or LM Studio, another vendor's
    compatible API, or OpenAI's own, whose newer models fit ``OpenAI``, the Responses API,
    better. Reasoning a server streams as ``reasoning_content`` or ``reasoning`` arrives as a
    thinking part; thinking parts are not sent back, since Chat Completions takes none. Tool
    results become ``tool`` messages. Cache points are ignored: these servers cache on their
    own. No effort is sent: OpenAI's Chat Completions refuses it beside tools, and models that
    do not reason refuse it at all.

    Attributes:
        capabilities: What it supports, with its reference model, gpt-4.1-mini.
        stop_reasons: Each Chat Completions finish reason and the stop reason it means here.
        models: Each OpenAI model's price and window, as ``scripts/model_lists.py`` last wrote
            them. Another server's models are not listed: give such a provider a ``price`` to
            count costs, and a ``context_window``.
        exhausted: The code of a 429 that means the account's quota is spent, not a rate limit.
    """

    capabilities: ClassVar[frozenset[Capability]] = frozenset(
        {
            Capability.STRUCTURED_OUTPUT,
            Capability.SAMPLING,
            Capability.STOP_SEQUENCES,
            Capability.PROMPT_CACHE,
            Capability.EMBEDDING,
        },
    )
    models: ClassVar[dict[str, ModelInfo]] = ModelTable.of("openai")
    exhausted: ClassVar[frozenset[str]] = frozenset({"insufficient_quota"})
    stop_reasons: ClassVar[dict[str, StopReason]] = {
        "stop": StopReason.END_TURN,
        "tool_calls": StopReason.TOOL_CALLS,
        "function_call": StopReason.TOOL_CALLS,
        "length": StopReason.MAX_TOKENS,
        "content_filter": StopReason.REFUSAL,
    }

    name: str = Field(
        default="openai",
        description="The provider's name, as its errors report it, such as ollama for a local "
        "server.",
    )
    model: OpenAIModel | str = Field(
        description="The model it asks for, such as gpt-5.4-nano, or a local server's own model "
        "id. The known OpenAI ones are offered as completions.",
    )
    base_url: str = Field(
        default="https://api.openai.com/v1",
        description="The API's address, such as http://localhost:11434/v1 for Ollama. Local "
        "servers need no api_key.",
    )

    async def stream(self, prompt: Prompt) -> AsyncGenerator[Chunk]:
        """Send ``prompt`` to ``/chat/completions`` and yield the reply as it streams.

        Parts are numbered in the order they first appear: reasoning, text, then each tool call.

        Raises:
            ProviderError: The API answered with an error status after any retries, or sent an
                error in the stream.
        """
        keyed = {"authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        headers = {**prompt.headers, **keyed}
        body = self.body(prompt)
        async with self.send("/chat/completions", body, headers) as response:
            positions: dict[object, int] = {}
            named = False
            async for _, data in server_events(response.aiter_text()):
                if data == "[DONE]":
                    break
                event = json.loads(data)
                if "error" in event:
                    raise ProviderError(
                        f"{self.name} broke off the reply: {event['error'].get('message')}",
                        context={"provider": self.name},
                    )
                if not named and event.get("model"):
                    named = True
                    yield Chunk(model=event["model"])
                if event.get("usage"):
                    yield Chunk(usage=self.usage(event["usage"]))
                for choice in event.get("choices") or []:
                    for chunk in self.deltas(choice, positions):
                        yield chunk

    def body(self, prompt: Prompt) -> dict[str, Any]:
        """Return the Chat Completions request body for ``prompt``."""
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [entry for message in prompt.messages for entry in self.entries(message)],
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if prompt.tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters,
                    },
                }
                for tool in prompt.tools
            ]
        if prompt.tools and not prompt.use_tools:
            body["tool_choice"] = "none"
        if prompt.max_tokens is not None:
            body["max_completion_tokens"] = prompt.max_tokens
        if prompt.output is not None:
            schema = {"name": "output", "schema": prompt.output}
            body["response_format"] = {"type": "json_schema", "json_schema": schema}
        if prompt.stop_sequences:
            body["stop"] = prompt.stop_sequences
        if prompt.temperature is not None:
            body["temperature"] = prompt.temperature
        if prompt.top_p is not None:
            body["top_p"] = prompt.top_p
        return body

    def entries(self, message: Message) -> list[dict[str, Any]]:
        """Return the Chat Completions messages one transcript message becomes.

        An assistant message is one entry with its text and tool calls. Any other message
        becomes one ``tool`` entry per tool result, then one entry for its text and files. A
        ``tool`` entry holds text alone, so the files of the results go in the last entry too.
        """
        if message.role is Role.ASSISTANT:
            text = "".join(part.text for part in message.parts if isinstance(part, Text))
            entry: dict[str, Any] = {"role": "assistant", "content": text or None}
            calls = [part for part in message.parts if isinstance(part, ToolCall)]
            if calls:
                entry["tool_calls"] = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.name, "arguments": call.arguments or "{}"},
                    }
                    for call in calls
                ]
            return [entry]
        results = [part for part in message.parts if isinstance(part, ToolResult)]
        entries: list[dict[str, Any]] = [
            {
                "role": "tool",
                "tool_call_id": part.call_id,
                "content": "".join(item.text for item in part.content if isinstance(item, Text)),
            }
            for part in results
        ]
        returned = [item for part in results for item in part.content if isinstance(item, File)]
        own = [part for part in message.parts if isinstance(part, Text | Compaction | File)]
        content = [*returned, *own]
        if not any(isinstance(part, File) for part in content):
            text = "".join(part.text for part in content if not isinstance(part, File))
            if text:
                entries.append({"role": message.role.value, "content": text})
        else:
            items = [self.content(part) for part in content]
            entries.append({"role": message.role.value, "content": items})
        return entries

    def content(self, part: Text | Compaction | File) -> dict[str, Any]:
        """Return the content item for a part of a user or system message."""
        if isinstance(part, Text | Compaction):
            return {"type": "text", "text": part.text}
        if part.written is not None:
            return {"type": "text", "text": part.written}
        inline = base64.b64encode(part.data or b"").decode()
        address = part.url or f"data:{part.media_type};base64,{inline}"
        if part.media_type.startswith("image/"):
            return {"type": "image_url", "image_url": {"url": address}}
        return {"type": "file", "file": {"filename": part.name or "file", "file_data": address}}

    def deltas(self, choice: dict[str, Any], positions: dict[object, int]) -> list[Chunk]:
        """Return the chunks one streamed choice adds, numbering new parts in ``positions``."""
        delta = choice.get("delta") or {}
        chunks: list[Chunk] = []
        reasoning = delta.get("reasoning_content") or delta.get("reasoning")
        streamed = (("thinking", Thinking(), reasoning), ("text", Text(), delta.get("content")))
        for key, part, text in streamed:
            if not text:
                continue
            new = key not in positions
            positions.setdefault(key, len(positions))
            chunks.append(Chunk(index=positions[key], part=part if new else None, text=text))
        for call in delta.get("tool_calls") or []:
            function = call.get("function") or {}
            key = ("tool", call.get("index", 0))
            if key not in positions:
                positions[key] = len(positions)
                started = ToolCall(id=call.get("id") or "", name=function.get("name") or "")
                chunks.append(Chunk(index=positions[key], part=started))
            if function.get("arguments"):
                chunks.append(Chunk(index=positions[key], text=function["arguments"]))
        if choice.get("finish_reason"):
            reason = choice["finish_reason"]
            chunks.append(Chunk(stop=self.stop_reasons.get(reason, StopReason.END_TURN)))
        return chunks

    @staticmethod
    def usage(raw: dict[str, Any]) -> Usage:
        """Return the usage a Chat Completions usage object reports.

        Prompt tokens include cached ones, so cache reads and writes are taken out of the input.
        """
        details = raw.get("prompt_tokens_details") or {}
        cached = details.get("cached_tokens") or 0
        written = details.get("cache_write_tokens") or 0
        return Usage(
            input_tokens=(raw.get("prompt_tokens") or 0) - cached - written,
            output_tokens=raw.get("completion_tokens") or 0,
            cache_read_tokens=cached,
            cache_write_tokens=written,
        )
