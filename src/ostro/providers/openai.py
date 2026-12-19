"""OpenAI-compatible — the Chat Completions adapter over raw HTTP, and the plugin that loads it."""

import base64
import json
from collections.abc import AsyncGenerator
from typing import Any, ClassVar

import httpx2

from ostro.kernel import BasePlugin, Context, io
from ostro.lib.exceptions import ProviderError
from ostro.lib.sse import server_events
from ostro.messages import (
    Chunk,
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
from ostro.providers.base import BaseProvider, ProviderFor
from ostro.providers.models import OpenAIConfig, Prompt


class OpenAIProvider(BaseProvider):
    """Streams replies from an OpenAI-compatible Chat Completions API.

    That is OpenAI itself, or a local server such as Ollama, vLLM, llama.cpp or LM Studio.
    Reasoning a server streams as ``reasoning_content`` or ``reasoning`` arrives as a thinking
    part; thinking parts are not sent back, since Chat Completions takes none. Tool results
    become ``tool`` messages. Cache points are ignored: these servers cache on their own.

    Attributes:
        stop_reasons: Each Chat Completions finish reason and the stop reason it means here.
    """

    stop_reasons: ClassVar[dict[str, StopReason]] = {
        "stop": StopReason.END_TURN,
        "tool_calls": StopReason.TOOL_CALLS,
        "function_call": StopReason.TOOL_CALLS,
        "length": StopReason.MAX_TOKENS,
        "content_filter": StopReason.REFUSAL,
    }

    def __init__(self, name: str, client: httpx2.AsyncClient, *, api_key: str = "") -> None:
        super().__init__(name, client)
        self._api_key = api_key

    @io
    async def stream(self, prompt: Prompt) -> AsyncGenerator[Chunk]:
        """Send ``prompt`` to ``/chat/completions`` and yield the reply as it streams.

        Parts are numbered in the order they first appear: reasoning, text, then each tool call.

        Raises:
            ProviderError: The API answered with an error status, or sent an error in the stream.
        """
        headers = {"authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        body = self.body(prompt)
        async with self.client.stream(
            "POST", "/chat/completions", json=body, headers=headers,
        ) as response:
            if response.status_code != 200:
                await response.aread()
                raise ProviderError(
                    f"{self.name} answered {response.status_code}: {response.text}",
                    context={"provider": self.name, "status": response.status_code},
                )
            positions: dict[object, int] = {}
            named = False
            async for _, data in server_events(response.aiter_lines()):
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
            "model": prompt.model,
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
        if prompt.max_tokens is not None:
            body["max_completion_tokens"] = prompt.max_tokens
        if prompt.effort is not None:
            body["reasoning_effort"] = prompt.effort.value
        if prompt.stop_sequences:
            body["stop"] = prompt.stop_sequences
        return body

    def entries(self, message: Message) -> list[dict[str, Any]]:
        """Return the Chat Completions messages one transcript message becomes.

        An assistant message is one entry with its text and tool calls. Any other message
        becomes one ``tool`` entry per tool result, then one entry for its text and files.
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
        entries: list[dict[str, Any]] = [
            {
                "role": "tool",
                "tool_call_id": part.call_id,
                "content": "".join(item.text for item in part.content if isinstance(item, Text)),
            }
            for part in message.parts
            if isinstance(part, ToolResult)
        ]
        content = [part for part in message.parts if isinstance(part, Text | File)]
        if all(isinstance(part, Text) for part in content):
            text = "".join(part.text for part in content if isinstance(part, Text))
            if text:
                entries.append({"role": message.role.value, "content": text})
        else:
            items = [self.content(part) for part in content]
            entries.append({"role": message.role.value, "content": items})
        return entries

    def content(self, part: Text | File) -> dict[str, Any]:
        """Return the content item for a text or file part of a user or system message."""
        if isinstance(part, Text):
            return {"type": "text", "text": part.text}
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


class OpenAIPlugin(BasePlugin[OpenAIConfig]):
    """Loads an ``OpenAIProvider`` and answers provider lookups for its name.

    Load it once per server, each with its own name: ``openai``, ``ollama``, ``vllm``.
    """

    async def apply(self, ctx: Context, config: OpenAIConfig) -> None:
        """Open the HTTP client, closed when the plugin stops, and answer lookups."""
        client = httpx2.AsyncClient(base_url=config.base_url, timeout=config.timeout_seconds)
        ctx.effect(client.aclose)
        api_key = config.api_key.get_secret_value()
        provider = OpenAIProvider(config.name, client, api_key=api_key)
        ctx.on(ProviderFor, provider.answer)
