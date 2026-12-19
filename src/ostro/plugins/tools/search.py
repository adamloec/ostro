"""Tool search — a run's tools are held back from the model until it finds them."""

import json
import re
from collections.abc import Awaitable, Callable, Sequence
from typing import ClassVar

from pydantic import BaseModel, Field

from ostro.agent import Run, StreamReply
from ostro.kernel import BasePlugin, Context
from ostro.messages import Text, ToolCall, ToolResult
from ostro.providers import ToolSpec
from ostro.tools import RunTool, Tool


class ToolSearchConfig(BaseModel):
    """Which tools stay in view, and how many one search finds."""

    visible: list[str] = Field(
        default_factory=list, description="Tools always offered beside the search, by name.",
    )
    results: int = Field(default=5, description="The most tools one search finds.")


class ToolSearch(BasePlugin[ToolSearchConfig]):
    """Offers a run's tools only once the model finds them with ``search_tools``.

    Every request carries the tools in ``visible``, the ``search_tools`` tool, and each tool an
    earlier search in the conversation found, so a run with many tools sends few of them. A
    search matches the words of its query against each tool's name and description. Nothing is
    kept between requests: what has been found is read again from the transcript, so the
    plugin's place among the others, and a durable run's replays, change nothing.

    Attributes:
        name: The search tool's name.
        spec: The search tool as the model sees it.
    """

    name: ClassVar[str] = "search_tools"
    spec: ClassVar[ToolSpec] = ToolSpec(
        name="search_tools",
        description="Find tools by what they do. The tools it finds can be called from your "
        "next reply. Search before you say you cannot do something.",
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "What a tool should do, in a few words.",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    )

    async def apply(self, ctx: Context, config: ToolSearchConfig) -> None:
        """Narrow each request's tools, and answer each search."""
        ctx.on(StreamReply, self.narrow)
        ctx.on(RunTool, self.search)

    @staticmethod
    def matches(tools: Sequence[Tool], query: str, limit: int) -> list[Tool]:
        """Return up to ``limit`` tools sharing words with ``query``, the most shared first."""
        words = set(re.findall(r"\w+", query.lower()))
        scored = [
            (len(words & set(re.findall(r"\w+", f"{tool.name} {tool.description}".lower()))), tool)
            for tool in tools
            if tool.name != ToolSearch.name
        ]
        found = sorted((pair for pair in scored if pair[0]), key=lambda pair: -pair[0])
        return [tool for _, tool in found[:limit]]

    def found(self, run: Run) -> set[str]:
        """Return the names of the tools every search in the run's conversation found."""
        queries = [
            json.loads(part.arguments or "{}").get("query", "")
            for message in run.messages
            for part in message.parts
            if isinstance(part, ToolCall) and part.name == ToolSearch.name
        ]
        tools = list(run.tools.values())
        limit = self.config.results
        return {tool.name for query in queries for tool in ToolSearch.matches(tools, query, limit)}

    async def narrow(
        self, event: StreamReply, proceed: Callable[[StreamReply], Awaitable[object]],
    ) -> object:
        """Send only the visible tools, the ones found so far, and the search."""
        shown = {*self.config.visible, *self.found(event.run)}
        kept = [spec for spec in event.prompt.tools if spec.name in shown]
        prompt = event.prompt.model_copy(update={"tools": [*kept, ToolSearch.spec]})
        return await proceed(StreamReply(prompt, event.run))

    async def search(
        self, event: RunTool, proceed: Callable[[RunTool], Awaitable[ToolResult]],
    ) -> ToolResult:
        """Answer a call to ``search_tools`` with the tools it finds; pass on any other call."""
        if event.call.name != ToolSearch.name:
            return await proceed(event)
        query = json.loads(event.call.arguments or "{}").get("query", "")
        tools = ToolSearch.matches(list(event.run.tools.values()), query, self.config.results)
        listed = "\n".join(f"- {tool.name}: {tool.description}" for tool in tools)
        said = (
            f"These tools can be called now:\n{listed}"
            if tools
            else f"No tool matches {query!r}. Try other words."
        )
        return ToolResult(call_id=event.call.id, content=[Text(text=said)])
