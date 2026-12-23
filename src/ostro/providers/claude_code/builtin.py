"""Claude Code's own tools: running one in a run, and reading and changing what it returns."""

import base64
import json
import sys
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, ClassVar, Self

from ostro.core.messages import File, Text, ToolCall, ToolResult
from ostro.core.tools import Tool


@dataclass(frozen=True)
class BuiltIn(Tool):
    """A tool Claude Code runs itself: its ``function`` is given the call, and returns the result.

    Its result is not cut to the agent's ``result_chars``: Claude Code cuts its own.

    Attributes:
        reading: Those that change nothing. Claude Code keeps the ones that read files to its
            folder. The rest of them only keep its notes, or start a subagent, whose own calls
            go through the run. The web tools are not among them: what they ask for leaves the
            machine.
        editing: Those that change a file and nothing else, each with the argument that names it.
        together: Those that change nothing here, and so can run at the same time as others.
    """

    reading: ClassVar[frozenset[str]] = frozenset(
        {
            "Agent", "Glob", "Grep", "Read", "TaskCreate", "TaskGet", "TaskList", "TaskUpdate",
            "TodoWrite",
        },
    )
    editing: ClassVar[dict[str, str]] = {
        "Edit": "file_path",
        "MultiEdit": "file_path",
        "NotebookEdit": "notebook_path",
        "Write": "file_path",
    }
    together: ClassVar[frozenset[str]] = reading | {"WebFetch", "WebSearch"}

    @classmethod
    def named(cls, name: str, function: Callable[[ToolCall], Awaitable[ToolResult]]) -> Self:
        """Return the tool ``name``, marked as changing anything unless less is known of it."""
        return cls(
            name,
            "One of Claude Code's own tools.",
            {"type": "object"},
            function,  # type: ignore[arg-type]
            reads_only=name in cls.reading,
            runs_alone=name not in cls.together,
            acts_on="command" if name == "Bash" else cls.editing.get(name),
            edits=name in cls.editing,
            result_chars=sys.maxsize,
        )

    async def run(self, call: ToolCall) -> ToolResult:
        """Have Claude Code run the tool, and return what it got."""
        return await self.function(call)  # type: ignore[return-value]

    @staticmethod
    def content(response: Any) -> list[Text | File]:
        """Return what a tool's ``response`` says, as the content of a result.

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
            case {"content": [{"type": "text"}, *_] as blocks}:
                return BuiltIn.content(blocks)
            case [{"type": "text"}, *_] as blocks:
                said = "\n".join(block.get("text") or json.dumps(block) for block in blocks)
            case _:
                said = json.dumps(response)
        return [Text(text=said)]

    @staticmethod
    def changed(response: Any, text: str) -> Any:
        """Return ``response`` saying ``text`` instead, in its own form, or None if it cannot.

        Claude Code ignores a changed response in any other form.
        """
        said = [{"type": "text", "text": text}]
        match response:
            case str():
                return text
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
            case {"content": [*_]}:
                return {**response, "content": said}
            case [{"type": _}, *_]:
                return said
        return None
