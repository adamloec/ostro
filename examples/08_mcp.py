"""MCP: a server's tools go in the same list as your own.

    ANTHROPIC_API_KEY=... uv run examples/08_mcp.py

A tool is a tool wherever it comes from. Put an MCP server in ``tools`` beside your functions:
a run opens it, lists its tools, and closes it at the end. ``StdioServer`` runs one as a child
process; ``HttpServer`` reaches one at a URL. Hold one open across runs with ``async with``.
"""

import asyncio
import os
import sys
from pathlib import Path

from ostro import Agent, tool
from ostro.protocols.mcp import StdioServer
from ostro.providers import Anthropic


@tool
async def today() -> str:
    """Get today's date."""
    return "2026-12-19"


async def main() -> None:
    """Keep two dated notes on the example server, then read them back."""
    notes = StdioServer(command=[sys.executable, str(Path(__file__).parent / "notes_server.py")])
    agent = Agent(
        provider=Anthropic(model="claude-opus-5-5", api_key=os.environ["ANTHROPIC_API_KEY"]),
        instructions="Keep notes with the note tools. Start each note with today's date.",
        tools=[today, notes],
    )

    async with notes:
        await agent.run("Note that the printer is fixed, and that the meeting moved to Friday.")
        run = await agent.run("What notes do I have? List them.")

    print(run.text)


if __name__ == "__main__":
    asyncio.run(main())
