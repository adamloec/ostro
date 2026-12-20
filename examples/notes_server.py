"""A tiny MCP server on standard input and output, for ``08_mcp.py`` to run.

It keeps notes in memory and offers two tools, ``add_note`` and ``list_notes``. It speaks the
2025-11-25 protocol, with its ``initialize`` handshake, in plain JSON-RPC: a real server would
use an MCP library, and Ostro talks to either the same way.
"""

import json
import sys
from typing import Any, ClassVar


class Notes:
    """The server: its tools, and the notes it holds."""

    tools: ClassVar[list[dict[str, Any]]] = [
        {
            "name": "add_note",
            "description": "Keep a note.",
            "inputSchema": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        },
        {
            "name": "list_notes",
            "description": "List every note kept so far.",
            "inputSchema": {"type": "object", "properties": {}},
        },
    ]

    def __init__(self) -> None:
        """Start with no notes."""
        self.notes: list[str] = []

    def serve(self) -> None:
        """Answer each request a line on standard input brings, until it closes."""
        for line in sys.stdin:
            message = json.loads(line)
            if "id" in message:
                print(json.dumps({"jsonrpc": "2.0", "id": message["id"], **self.answer(message)}))
                sys.stdout.flush()

    def answer(self, message: dict[str, Any]) -> dict[str, Any]:
        """Return the result, or the error, for one request."""
        method, params = message["method"], message.get("params", {})
        if method == "initialize":
            return {"result": {"protocolVersion": "2025-11-25", "capabilities": {"tools": {}}}}
        if method == "tools/list":
            return {"result": {"tools": self.tools}}
        if method == "tools/call" and params["name"] == "add_note":
            self.notes.append(params["arguments"]["text"])
            return {"result": {"content": [{"type": "text", "text": "Kept."}]}}
        if method == "tools/call" and params["name"] == "list_notes":
            listed = "\n".join(f"- {note}" for note in self.notes) or "No notes yet."
            return {"result": {"content": [{"type": "text", "text": listed}]}}
        return {"error": {"code": -32601, "message": f"No method {method}"}}


if __name__ == "__main__":
    Notes().serve()
