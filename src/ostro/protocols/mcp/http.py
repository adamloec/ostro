"""An MCP server spoken to over HTTP."""

import json
from typing import Any

import httpx2
from pydantic import Field, PrivateAttr

from ostro.lib.exceptions import MCPError
from ostro.lib.sse import server_events
from ostro.protocols.mcp.server import BaseMCPServer


class HttpServer(BaseMCPServer):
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
