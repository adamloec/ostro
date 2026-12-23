"""Claude Code's built-in tools: what each does, and how to read and change what it returns."""

import base64
import json
from typing import Any

from ostro.core.messages import File, Text
from ostro.core.tools import Tool


class BuiltIn:
    """The tools Claude Code runs itself, offered beside an agent's own.

    Those marked as only reading are kept to its folder by Claude Code. The web tools are not
    marked so: what they ask for leaves the machine.
    """

    @staticmethod
    async def elsewhere(**arguments: Any) -> str:
        """Stand in for a tool's function, which is Claude Code's own."""
        raise RuntimeError("Claude Code runs this tool, in a run of its own")

    @staticmethod
    def tool(
        name: str, description: str, *, reads_only: bool = False, runs_alone: bool = False,
    ) -> Tool:
        """Return the built-in tool ``name``, with its marks."""
        return Tool(
            name,
            description,
            {"type": "object"},
            BuiltIn.elsewhere,
            reads_only=reads_only,
            runs_alone=runs_alone,
        )

    @staticmethod
    def all() -> dict[str, Tool]:
        """Return every built-in tool Ostro offers, by name."""
        offered = [
            BuiltIn.tool("Read", "Reads a file.", reads_only=True),
            BuiltIn.tool("Glob", "Lists the files whose paths match a pattern.", reads_only=True),
            BuiltIn.tool("Grep", "Finds the lines that match a pattern.", reads_only=True),
            BuiltIn.tool("Write", "Writes a file whole.", runs_alone=True),
            BuiltIn.tool("Edit", "Replaces text in a file.", runs_alone=True),
            BuiltIn.tool("Bash", "Runs a shell command.", runs_alone=True),
            BuiltIn.tool("WebFetch", "Reads a web page."),
            BuiltIn.tool("WebSearch", "Searches the web."),
        ]
        return {tool.name: tool for tool in offered}

    @staticmethod
    def content(response: Any) -> list[Text | File]:
        """Return what a built-in tool's ``response`` says, as the content of a result.

        One in a form not known here is given whole, as JSON.
        """
        match response:
            case str():
                said = response
            case {"type": "image", "file": {"base64": str(data), "type": str(kind)}}:
                return [File(media_type=kind, data=base64.b64decode(data))]
            case {"stdout": str(out), "stderr": str(err)}:
                said = "\n".join(filter(None, [out, err]))
            case {"file": {"content": str(said)}} | {"mode": _, "content": str(said)}:
                pass
            case {"filenames": [*names]}:
                said = "\n".join(names)
            case {"filePath": str(path)}:
                said = f"Wrote {path}"
            case {"url": _, "result": str(said)}:
                pass
            case _:
                said = json.dumps(response)
        return [Text(text=said)]

    @staticmethod
    def changed(response: Any, text: str) -> dict[str, Any] | None:
        """Return ``response`` saying ``text`` instead, in its own form, or None if it cannot.

        Claude Code ignores a changed response in any other form.
        """
        match response:
            case {"stdout": _, "stderr": _}:
                return {**response, "stdout": text, "stderr": "", "isImage": False}
            case {"file": {**file}}:
                lines = len(text.splitlines())
                shown = {"content": text, "numLines": lines, "startLine": 1, "totalLines": lines}
                path = file.get("filePath", "")
                return {"type": "text", "file": {"filePath": path, **shown}}
            case {"mode": _, "content": _}:
                return {**response, "content": text}
            case {"filenames": _}:
                return {**response, "filenames": [text], "numFiles": 1}
            case {"url": _, "result": _}:
                return {**response, "result": text}
            case {"query": _, "results": _}:
                return {**response, "results": [text]}
        return None
