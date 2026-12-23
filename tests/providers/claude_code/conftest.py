"""A stand-in for Anthropic's API, which the real Claude Code program asks for its replies."""

import asyncio
import json
import os
import shutil
from collections.abc import AsyncIterator, Callable
from typing import Any

import pytest

from ostro import Message, StopReason, Text, ToolCall
from ostro.providers import Anthropic


class FakeAnthropic:
    """Streams the replies it is given, one for each request of the main conversation.

    Attributes:
        replies: The replies to give, the last of them again and again. An int is an HTTP status
            to refuse with, and a string is text the reply breaks off after.
        requests: The body of every request it was sent, in order, but a subagent's.
        aside: The replies to give a subagent, whose prompt says SUBTASK.
        asides: The body of every request a subagent sent.
        titles: The titles to give a conversation, one for each request for one.
        keys: The credentials they came with.
        tokens: How many tokens it says each request held.
    """

    def __init__(self) -> None:
        self.replies: list[Message | int | str] = []
        self.requests: list[dict[str, Any]] = []
        self.aside: list[Message] = []
        self.asides: list[dict[str, Any]] = []
        self.titles: list[str] = []
        self.keys: set[str] = set()
        self.tokens = 10

    def read(self, call_id: str, request: dict[str, Any] | None = None) -> str:
        """Return what the model read as the result of a call, in the latest request or another."""
        for message in (request or self.requests[-1])["messages"]:
            for block in message["content"] if isinstance(message["content"], list) else []:
                if block.get("tool_use_id") == call_id:
                    return json.dumps(block["content"], ensure_ascii=False)
        raise AssertionError(f"The model read no result of {call_id}")

    async def serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        """Answer the requests of one connection."""
        try:
            while True:
                head = (await reader.readuntil(b"\r\n\r\n")).decode().split("\r\n")
                headers = dict(line.lower().split(": ", 1) for line in head[1:] if ": " in line)
                raw = await reader.readexactly(int(headers.get("content-length", 0)))
                if head[0].startswith("POST /v1/messages?") or head[0].startswith(
                    "POST /v1/messages ",
                ):
                    body = json.loads(raw)
                    nested = "SUBTASK" in json.dumps(body["messages"][0])
                    asked = self.asides if nested else self.requests
                    replies = self.aside if nested else self.replies
                    if "<session>" in json.dumps(body["messages"]):
                        title = Text(text=json.dumps({"title": self.titles.pop(0)}))
                        reply = Message(role="assistant", parts=[title])
                    else:
                        asked.append(body)
                        reply = replies[min(len(asked), len(replies)) - 1]
                    self.keys.add(headers.get("x-api-key") or headers.get("authorization", ""))
                    if isinstance(reply, int):
                        said = {"type": "invalid_request_error", "message": "No, says the API"}
                        body = json.dumps({"type": "error", "error": said}).encode()
                        self.send(writer, reply, "application/json", body)
                    elif isinstance(reply, str):
                        broken = Message(role="assistant", parts=[Text(text=reply)])
                        body = self.stream(broken).split(b"event: content_block_stop")[0]
                        self.send(writer, 200, "text/event-stream", body, short=99)
                        await writer.drain()
                        await asyncio.sleep(0.2)
                        writer.transport.abort()
                    else:
                        self.send(writer, 200, "text/event-stream", self.stream(reply))
                else:
                    self.send(writer, 404, "application/json", b"{}")
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()

    def stream(self, reply: Message) -> bytes:
        """Return ``reply`` as the events the API streams."""
        usage = {"input_tokens": self.tokens}
        opening = {"model": "claude-opus-5-5", "content": [], "usage": usage}
        events: list[dict[str, Any]] = [
            {"type": "message_start", "message": {
                "id": f"msg_{len(self.requests)}_{len(self.asides)}",
                "type": "message", "role": "assistant",
                "stop_reason": None, **opening,
            }},
        ]
        for index, part in enumerate(reply.parts):
            if isinstance(part, ToolCall):
                block = {"type": "tool_use", "id": part.id, "name": part.name, "input": {}}
                delta = {"type": "input_json_delta", "partial_json": part.arguments}
            else:
                block = {"type": "text", "text": ""}
                delta = {"type": "text_delta", "text": part.text}
            events += [
                {"type": "content_block_start", "index": index, "content_block": block},
                {"type": "content_block_delta", "index": index, "delta": delta},
                {"type": "content_block_stop", "index": index},
            ]
        reasons = {reason: name for name, reason in reversed(Anthropic.stop_reasons.items())}
        stop = reasons[reply.stop or StopReason.END_TURN]
        events += [
            {"type": "message_delta", "delta": {"stop_reason": stop},
             "usage": {"output_tokens": 5}},
            {"type": "message_stop"},
        ]
        return "".join(
            f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events
        ).encode()

    @staticmethod
    def send(
        writer: asyncio.StreamWriter, status: int, kind: str, body: bytes, short: int = 0,
    ) -> None:
        """Send one response, promising ``short`` more bytes than there are."""
        head = f"HTTP/1.1 {status} -\r\ncontent-type: {kind}\r\n"
        writer.write(f"{head}content-length: {len(body) + short}\r\n\r\n".encode() + body)


@pytest.fixture
async def anthropic(tmp_path, monkeypatch) -> AsyncIterator[FakeAnthropic]:
    """The stand-in, where Claude Code sends its requests, whatever this machine's own is set to."""
    for name in list(os.environ):
        if name.startswith(("ANTHROPIC", "CLAUDE")):
            monkeypatch.delenv(name)
    api = FakeAnthropic()
    async with await asyncio.start_server(api.serve, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{port}")
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude-config"))
        monkeypatch.setenv("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1")
        monkeypatch.setenv("CLAUDE_CODE_MAX_RETRIES", "0")
        yield api
        server.close_clients()


@pytest.fixture
def program() -> str:
    """The Claude Code program on this machine."""
    return shutil.which("claude") or pytest.skip("Claude Code is not installed")


@pytest.fixture
def adapter() -> str:
    """The program that speaks ACP for it, on this machine."""
    found = shutil.which("claude-agent-acp")
    return found or pytest.skip("Claude Code's ACP adapter is not installed")


@pytest.fixture
def calls() -> Callable[..., ToolCall]:
    """Make a tool call by its id, its tool's name and its arguments."""
    def call(call_id: str, name: str, **arguments: Any) -> ToolCall:
        return ToolCall(id=call_id, name=name, arguments=json.dumps(arguments))
    return call
