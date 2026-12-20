"""MCP — tools from Model Context Protocol servers, over stdio or HTTP.

    github = StdioServer(command=["github-mcp-server", "stdio"])
    agent = Agent(provider=claude, tools=[search, github])

A server speaking the current protocol, which carries its metadata on every request, is used as
it is. One from before it gets the ``initialize`` handshake first. Only tools are taken from a
server: its prompts, resources and other features are not.
"""

import asyncio
import base64
import itertools
import json
import os
from abc import ABC, abstractmethod
from contextlib import suppress
from functools import partial
from types import TracebackType
from typing import Any, ClassVar, Self

import httpx2
from pydantic import BaseModel, Field, PrivateAttr

from ostro.lib.exceptions import MCPError
from ostro.lib.sse import server_events
from ostro.messages import File, Text
from ostro.tools import Tool


class BaseServer(BaseModel, ABC):
    """Base for a connection to an MCP server: the protocol, over the transport a subclass adds.

    In an agent's tools, each run opens the server and closes it when the run ends. Open it with
    ``async with`` to keep one connection across runs: entering it while it is open uses that
    connection, which closes when the outermost ``async with`` ends. Opening connects and learns
    the server's protocol version.

    Attributes:
        modern: The protocol version that carries its metadata on every request.
        legacy: The newest version that opens with the ``initialize`` handshake.
        client: How Ostro introduces itself to a server.
    """

    modern: ClassVar[str] = "2026-07-28"
    legacy: ClassVar[str] = "2025-11-25"
    client: ClassVar[dict[str, str]] = {"name": "ostro", "version": "0"}

    timeout_seconds: float = Field(default=60, description="How long one request may take.")
    probe_seconds: float = Field(
        default=5,
        description="How long to wait for an answer to the opening probe; a server from before "
        "the current protocol may never answer it.",
    )
    _version: str | None = PrivateAttr(default=None)
    _ids: itertools.count[int] = PrivateAttr(default_factory=itertools.count)
    _opened: int = PrivateAttr(default=0)
    _opening: asyncio.Lock = PrivateAttr(default_factory=asyncio.Lock)

    @abstractmethod
    async def connect(self) -> None:
        """Open the transport."""

    @abstractmethod
    async def close(self) -> None:
        """Close the transport."""

    @abstractmethod
    async def exchange(self, message: dict[str, Any]) -> dict[str, Any] | None:
        """Send one JSON-RPC message, and return the response to it: None for a notification.

        Raises:
            MCPError: The server could not be reached, or answered with something other than a
                JSON-RPC message.
        """

    async def negotiate(self) -> None:
        """Learn which protocol the server speaks, with the handshake when it is the older one.

        It asks ``server/discover`` in the current version. Any answer but a list of versions
        that includes it, or no answer within ``probe_seconds``, marks an older server, which
        gets ``initialize`` and ``notifications/initialized``.

        Raises:
            MCPError: The server refused the handshake too.
        """
        self._version = self.modern
        with suppress(MCPError, TimeoutError):
            async with asyncio.timeout(self.probe_seconds):
                found = await self.request("server/discover")
            if self.modern in found.get("supportedVersions", []):
                return
        self._version = None
        opening = {"protocolVersion": self.legacy, "capabilities": {}, "clientInfo": self.client}
        agreed = await self.request("initialize", opening)
        self._version = agreed["protocolVersion"]
        await self.exchange({"jsonrpc": "2.0", "method": "notifications/initialized"})

    async def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Send a request and return its result.

        In the current protocol the request carries the version and the client in ``_meta``.

        Raises:
            MCPError: The server answered with an error, or with a result Ostro cannot use,
                such as one asking for more input.
        """
        sent = dict(params or {})
        if self._version == self.modern:
            sent["_meta"] = {
                "io.modelcontextprotocol/protocolVersion": self.modern,
                "io.modelcontextprotocol/clientInfo": self.client,
                "io.modelcontextprotocol/clientCapabilities": {},
            }
        message = {"jsonrpc": "2.0", "id": next(self._ids), "method": method, "params": sent}
        response = await self.exchange(message) or {}
        if "error" in response or "result" not in response:
            failure = response.get("error") or {}
            raise MCPError(
                f"{method} failed: {failure.get('message', 'no result')}",
                context={"method": method, "code": failure.get("code")},
            )
        result = response["result"]
        kind = result.get("resultType", "complete")
        if kind != "complete":
            raise MCPError(f"{method} answered {kind}, which Ostro does not handle")
        return result

    async def tools(self) -> list[Tool]:
        """Return the server's tools, each calling the server when the model uses it.

        A tool the server annotates with ``readOnlyHint`` only reads.
        """
        listed: list[dict[str, Any]] = []
        cursor = None
        while True:
            page = await self.request("tools/list", {"cursor": cursor} if cursor else {})
            listed.extend(page.get("tools", []))
            cursor = page.get("nextCursor")
            if not cursor:
                break
        return [
            Tool(
                entry["name"],
                entry.get("description", ""),
                entry.get("inputSchema") or {"type": "object", "properties": {}},
                partial(self.call, entry["name"]),
                reads_only=bool((entry.get("annotations") or {}).get("readOnlyHint")),
            )
            for entry in listed
        ]

    async def call(self, name: str, /, **arguments: Any) -> list[Text | File]:
        """Call the server's tool ``name``, and return what it gave back.

        Raises:
            MCPError: The server failed the call, or the tool reported an error, whose text the
                error carries so the model can read it.
        """
        result = await self.request("tools/call", {"name": name, "arguments": arguments})
        content = [BaseServer.part(item) for item in result.get("content", [])]
        if result.get("isError"):
            said = " ".join(part.text for part in content if isinstance(part, Text))
            raise MCPError(said or f"{name} failed", context={"method": "tools/call"})
        return content

    @staticmethod
    def part(item: dict[str, Any]) -> Text | File:
        """Return one item of a tool's content as a part: text, a file, or else its JSON."""
        match item.get("type"):
            case "text":
                return Text(text=item["text"])
            case "image" | "audio":
                return File(media_type=item["mimeType"], data=base64.b64decode(item["data"]))
            case "resource" if "text" in item.get("resource", {}):
                return Text(text=item["resource"]["text"])
            case _:
                return Text(text=json.dumps(item))

    async def __aenter__(self) -> Self:
        async with self._opening:
            if not self._opened:
                await self.connect()
                try:
                    await self.negotiate()
                except BaseException:
                    await self.close()
                    raise
            self._opened += 1
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        async with self._opening:
            self._opened -= 1
            if not self._opened:
                await self.close()


class StdioServer(BaseServer):
    """An MCP server run as a child process, spoken to on its standard input and output.

    Its standard error passes through, so its logs show where this process's do.
    """

    command: list[str] = Field(description="The program and its arguments.")
    env: dict[str, str] = Field(
        default_factory=dict,
        repr=False,
        exclude=True,
        description="Variables added to this process's environment for the server, such as "
        "its API key. They never show in repr or a dump.",
    )
    _process: asyncio.subprocess.Process | None = PrivateAttr(default=None)
    _reader: asyncio.Task[None] | None = PrivateAttr(default=None)
    _waiting: dict[int, asyncio.Future[dict[str, Any]]] = PrivateAttr(default_factory=dict)

    async def connect(self) -> None:
        """Start the server, and the task that reads what it sends."""
        self._process = await asyncio.create_subprocess_exec(
            *self.command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            env={**os.environ, **self.env},
            limit=2**24,
        )
        self._reader = asyncio.create_task(self.read())

    async def close(self) -> None:
        """Close the server's input, and stop it if it has not ended within two seconds."""
        if self._process is not None and self._process.returncode is None:
            if self._process.stdin is not None:
                self._process.stdin.close()
            try:
                await asyncio.wait_for(self._process.wait(), 2)
            except TimeoutError:
                self._process.kill()
                await self._process.wait()
        if self._reader is not None:
            self._reader.cancel()
            with suppress(asyncio.CancelledError):
                await self._reader

    async def read(self) -> None:
        """Give each response to the request waiting for it, until the server's output ends.

        A request from the server is answered: a ping with an empty result, anything else with
        method not found. Notifications are ignored.
        """
        assert self._process is not None and self._process.stdout is not None
        async for line in self._process.stdout:
            with suppress(ValueError):
                message = json.loads(line)
                if "method" not in message:
                    waiting = self._waiting.get(message.get("id"))
                    if waiting is not None and not waiting.done():
                        waiting.set_result(message)
                elif "id" in message:
                    known = message["method"] == "ping"
                    unknown = {"code": -32601, "message": "Method not found"}
                    answer = {"result": {}} if known else {"error": unknown}
                    await self.write({"jsonrpc": "2.0", "id": message["id"], **answer})
        for waiting in self._waiting.values():
            if not waiting.done():
                waiting.set_exception(MCPError("The server's output ended"))

    async def write(self, message: dict[str, Any]) -> None:
        """Send one message as a line on the server's input."""
        assert self._process is not None and self._process.stdin is not None
        self._process.stdin.write(json.dumps(message).encode() + b"\n")
        await self._process.stdin.drain()

    async def exchange(self, message: dict[str, Any]) -> dict[str, Any] | None:
        """Send ``message`` and wait for the response with its id, up to ``timeout_seconds``."""
        if "id" not in message:
            await self.write(message)
            return None
        waiting = asyncio.get_running_loop().create_future()
        self._waiting[message["id"]] = waiting
        try:
            await self.write(message)
            async with asyncio.timeout(self.timeout_seconds):
                return await waiting
        finally:
            self._waiting.pop(message["id"], None)


class HttpServer(BaseServer):
    """An MCP server at a URL, over the Streamable HTTP transport."""

    url: str = Field(description="The server's MCP endpoint.")
    headers: dict[str, str] = Field(
        default_factory=dict,
        repr=False,
        exclude=True,
        description="Sent with every request, such as an authorization header. They never show "
        "in repr or a dump.",
    )
    _given: httpx2.AsyncClient | None = PrivateAttr(default=None)
    _client: httpx2.AsyncClient | None = PrivateAttr(default=None)
    _session: str | None = PrivateAttr(default=None)

    async def connect(self) -> None:
        """Take the HTTP client ``open`` gave it, or open its own."""
        self._client = self._given or httpx2.AsyncClient(timeout=self.timeout_seconds)

    def open(self, client: httpx2.AsyncClient) -> None:
        """Give it the HTTP client to send with, in place of its own, for the caller to close."""
        self._given = client

    async def close(self) -> None:
        """Close its own HTTP client, and end the session an older server gave it."""
        if self._client is not None and self._client is not self._given:
            await self._client.aclose()
        self._client = None
        self._session = None

    async def exchange(self, message: dict[str, Any]) -> dict[str, Any] | None:
        """POST ``message``, and read the response to it from a JSON body or an event stream.

        The protocol version, the method, the tool's name and an older server's session id
        ride along as headers.
        """
        assert self._client is not None
        headers = {
            **self.headers,
            "accept": "application/json, text/event-stream",
            "mcp-method": message["method"],
        }
        if self._version is not None:
            headers["mcp-protocol-version"] = self._version
        if message["method"] == "tools/call":
            headers["mcp-name"] = message["params"]["name"]
        if self._session is not None:
            headers["mcp-session-id"] = self._session
        try:
            async with self._client.stream("POST", self.url, json=message, headers=headers) as sent:
                self._session = sent.headers.get("mcp-session-id", self._session)
                if sent.status_code == 202:
                    return None
                if sent.headers.get("content-type", "").startswith("text/event-stream"):
                    async for _, data in server_events(sent.aiter_text()):
                        reply = json.loads(data)
                        if reply.get("id") == message.get("id"):
                            return reply
                    raise MCPError(f"The stream ended before answering {message['method']}")
                await sent.aread()
                if sent.headers.get("content-type", "").startswith("application/json"):
                    return sent.json()
                raise MCPError(
                    f"The server answered {sent.status_code}: {sent.text[:200]}",
                    context={"method": message["method"], "status": sent.status_code},
                )
        except httpx2.TransportError as error:
            raise MCPError(f"The server could not be reached: {error!r}") from error
