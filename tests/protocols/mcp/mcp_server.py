"""A small MCP server on standard input and output, for the MCP client's tests.

Run with ``--modern`` it speaks the current protocol and answers ``server/discover``; without, it
speaks the older one and refuses anything before ``initialize``. It lists its tools over two
pages, and holds ``add``, ``fail`` and ``picture``.
"""

import json
import sys
from typing import Any, ClassVar


class Server:
    """The server's state: which era it speaks, and whether the handshake is done."""

    pages: ClassVar[list[list[dict[str, Any]]]] = [
        [
            {
                "name": "add",
                "description": "Add two numbers.",
                "annotations": {"readOnlyHint": True},
                "inputSchema": {
                    "type": "object",
                    "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
                    "required": ["a", "b"],
                },
            },
        ],
        [
            {"name": "fail", "description": "Always fails."},
            {"name": "picture", "description": "Return a tiny image."},
        ],
    ]

    def __init__(self, modern: bool) -> None:
        self.modern = modern
        self.initialized = False

    def serve(self) -> None:
        for line in sys.stdin:
            received = json.loads(line)
            if "id" not in received:
                done = received["method"] == "notifications/initialized"
                self.initialized = self.initialized or done
                continue
            reply = {"jsonrpc": "2.0", "id": received["id"], **self.answer(received)}
            print(json.dumps(reply), flush=True)

    def answer(self, message: dict[str, Any]) -> dict[str, Any]:
        method, params = message["method"], message.get("params", {})
        stated = params.get("_meta", {}).get("io.modelcontextprotocol/protocolVersion")
        if method == "server/discover":
            if not self.modern:
                return {"error": {"code": -32601, "message": "Method not found"}}
            return {"result": {"resultType": "complete", "supportedVersions": ["2026-07-28"]}}
        if method == "initialize" and not self.modern:
            return {"result": {"protocolVersion": "2025-11-25", "capabilities": {"tools": {}}}}
        if (self.modern and stated != "2026-07-28") or (not self.modern and not self.initialized):
            return {"error": {"code": -32600, "message": "Not ready"}}
        if method == "tools/list":
            page = int(params.get("cursor", "0"))
            more = {"nextCursor": str(page + 1)} if page + 1 < len(self.pages) else {}
            return {"result": {"tools": self.pages[page], **more}}
        if method == "tools/call" and params["name"] == "add":
            total = params["arguments"]["a"] + params["arguments"]["b"]
            return {"result": {"content": [{"type": "text", "text": str(total)}]}}
        if method == "tools/call" and params["name"] == "fail":
            failed = [{"type": "text", "text": "It broke."}]
            return {"result": {"content": failed, "isError": True}}
        if method == "tools/call" and params["name"] == "picture":
            image = {"type": "image", "mimeType": "image/png", "data": "iVBORw=="}
            return {"result": {"content": [image]}}
        return {"error": {"code": -32601, "message": "Method not found"}}


if __name__ == "__main__":
    Server(modern="--modern" in sys.argv).serve()
