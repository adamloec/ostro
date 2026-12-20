"""Streaming: a run yields what happens as it happens.

    ANTHROPIC_API_KEY=... uv run examples/02_streaming.py

``Agent.stream`` starts a run that goes as you iterate it. Text and thinking arrive in pieces,
each holding what the model just wrote; a tool call arrives whole once the reply is done, then
its result once the tool has run. ``Agent.run`` is the same loop, iterated for you.
"""

import asyncio
import os

from ostro import Agent, tool
from ostro.messages import Text, ToolCall, ToolResult
from ostro.providers import Anthropic


@tool
async def population(city: str) -> str:
    """Get a city's population."""
    return {"paris": "2.1 million", "tokyo": "14 million"}.get(city.lower(), "unknown")


async def main() -> None:
    """Stream a run that calls a tool, printing each piece as it comes."""
    agent = Agent(
        provider=Anthropic(model="claude-opus-5-5", api_key=os.environ["ANTHROPIC_API_KEY"]),
        tools=[population],
    )

    stream = agent.stream("Which has more people, Paris or Tokyo? Answer in two sentences.")
    async for piece in stream:
        match piece:
            case Text():
                print(piece.text, end="", flush=True)
            case ToolCall():
                print(f"\n[calling {piece.name}({piece.arguments})]")
            case ToolResult():
                said = "".join(part.text for part in piece.content if isinstance(part, Text))
                print(f"[got {said}]")
    print(f"\n\n{len(stream.added)} messages added, {stream.usage.total} tokens")


if __name__ == "__main__":
    asyncio.run(main())
