"""Toolset — tools a program takes from Ostro over its ACP connection, with no server between."""

import base64
import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar
from urllib.parse import quote

from acp import schema

from ostro.core.messages import File, Text, ToolCall, ToolResult
from ostro.core.prompt import ToolSpec
from ostro.core.server import BaseServer
from ostro.protocols.mcp import HttpServer, StdioServer


@dataclass(frozen=True)
class Toolset:
    """Tools offered to a program as an MCP server that the ACP connection itself carries.

    Attributes:
        name: The server's name, unique on its connection.
        tools: What lists the tools, asked each time the program lists them.
        call: What runs a call. It is given the call, and the ``_meta`` the program sent with it.
            The call's id is the one the program reports it by, or the request's own when the
            program does not say. It is cancelled when the program gives the call up.
        version: The MCP version that carries its metadata on every request, the one ACP carries.
    """

    version: ClassVar[str] = "2026-07-28"

    name: str
    tools: Callable[[], Sequence[ToolSpec]]
    call: Callable[[ToolCall, dict[str, Any]], Awaitable[ToolResult]]

    async def answer(self, method: str, params: dict[str, Any], call_id: str) -> dict[str, Any]:
        """Answer one MCP request, as the outcome ACP sends back: a result, or an error."""
        match method:
            case "server/discover":
                result: dict[str, Any] = {
                    "supportedVersions": [self.version],
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": self.name, "version": "0"},
                }
            case "tools/list":
                result = {"tools": [Toolset.listed(spec) for spec in self.tools()]}
            case "tools/call":
                arguments = json.dumps(params.get("arguments") or {})
                call = ToolCall(id=call_id, name=params["name"], arguments=arguments)
                done = await self.call(call, params.get("_meta") or {})
                content = [Toolset.block(part) for part in done.content]
                result = {
                    "content": [
                        part.model_dump(mode="json", by_alias=True, exclude_none=True)
                        for part in content
                    ],
                    "isError": done.is_error,
                }
            case _:
                return {"error": {"code": -32601, "message": f"Method not found: {method}"}}
        return {"result": {"resultType": "complete", **result}}

    @staticmethod
    def listed(spec: ToolSpec) -> dict[str, Any]:
        """Return a tool as MCP lists it."""
        return {
            "name": spec.name,
            "description": spec.description,
            "inputSchema": spec.parameters,
            "annotations": {"readOnlyHint": spec.reads_only},
        }

    @staticmethod
    def block(part: Text | File) -> Any:
        """Return text or a file as the content block that ACP and MCP share.

        An inline text file is sent as text, which every program reads.
        """
        text = part.text if isinstance(part, Text) else part.written
        if text is not None:
            return schema.TextContentBlock(text=text, type="text")
        kind, name = part.media_type.split("/")[0], part.name or "file"
        if part.data is None:
            return schema.ResourceContentBlock(
                type="resource_link", uri=part.url or "", name=name, mime_type=part.media_type,
            )
        data = base64.b64encode(part.data).decode()
        if kind == "image":
            return schema.ImageContentBlock(type="image", data=data, mime_type=part.media_type)
        if kind == "audio":
            return schema.AudioContentBlock(type="audio", data=data, mime_type=part.media_type)
        held = schema.BlobResourceContents(
            uri=f"file:///{quote(name)}", blob=data, mime_type=part.media_type,
        )
        return schema.EmbeddedResourceContentBlock(type="resource", resource=held)

    @staticmethod
    def part(block: Any) -> Text | File:
        """Return a content block as text or a file, as a model reads it.

        A link is text that names it, since what it leads to may be on this machine alone.
        """
        match block:
            case schema.TextContentBlock():
                return Text(text=block.text)
            case schema.ResourceContentBlock():
                return Text(text=f"[{block.name}]({block.uri})")
            case schema.EmbeddedResourceContentBlock(resource=held):
                if isinstance(held, schema.TextResourceContents):
                    return Text(text=f"{held.uri}:\n\n{held.text}")
                kind, data, name = held.mime_type, held.blob, held.uri.rsplit("/", 1)[-1]
            case _:
                kind, data, name = block.mime_type, block.data, None
        kind = kind or "application/octet-stream"
        return File(media_type=kind, data=base64.b64decode(data), name=name)

    @staticmethod
    def server(given: Any) -> BaseServer:
        """Return an MCP server a program gave a session, as one of an agent's tools.

        Raises:
            ValueError: It is of a kind that Ostro does not speak.
        """
        match given:
            case schema.McpServerStdio():
                env = {variable.name: variable.value for variable in given.env}
                return StdioServer(command=[given.command, *given.args], env=env)
            case schema.HttpMcpServer():
                headers = {header.name: header.value for header in given.headers}
                return HttpServer(url=given.url, headers=headers)
        raise ValueError(f"The MCP server {given.name} is of a kind that cannot be used")
