"""MCP — tools from Model Context Protocol servers, over stdio or HTTP.

    github = StdioServer(command=["github-mcp-server", "stdio"])
    agent = Agent(provider=claude, tools=[search, github])

A server speaking the current protocol, which carries its metadata on every request, is used as
it is. One from before it gets the ``initialize`` handshake first. Only tools are taken from a
server: its prompts, resources and other features are not.
"""

from __future__ import annotations

import asyncio
import base64
import itertools
import json
from abc import abstractmethod
from contextlib import suppress
from functools import partial
from types import TracebackType
from typing import Any, ClassVar, Self

from pydantic import Field, PrivateAttr

from ostro.core.messages import File, Text
from ostro.core.server import BaseServer
from ostro.core.tools import Tool
from ostro.lib.exceptions import MCPError


class BaseMCPServer(BaseServer):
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
        content = [BaseMCPServer.part(item) for item in result.get("content", [])]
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
