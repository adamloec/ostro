"""Conversations: go on from an earlier run, by its messages or by a session in a store.

    ANTHROPIC_API_KEY=... uv run examples/05_conversations.py

An agent keeps nothing between runs. Pass one run's ``messages`` as the next one's ``history``,
or give the agent a ``store`` and each run the same ``session``: the run loads what the store
holds for it and adds each message as it completes, so a crash loses nothing said before it.
``FileStore`` keeps each session as a JSON Lines file; ``MemoryStore`` keeps them in memory.
"""

import asyncio
import os
import tempfile
from pathlib import Path

from ostro import Agent
from ostro.providers import Anthropic
from ostro.storage import FileStore


async def main() -> None:
    """Hold one conversation both ways: by history, then by a session on disk."""
    provider = Anthropic(model="claude-opus-5-5", api_key=os.environ["ANTHROPIC_API_KEY"])
    agent = Agent(provider=provider, instructions="Answer in one short sentence.")

    first = await agent.run("My name is Ada and I live in Lyon.")
    second = await agent.run("Where do I live?", history=first.messages)
    print(second.text)

    with tempfile.TemporaryDirectory() as folder:
        keeper = Agent(provider=provider, store=FileStore(directory=Path(folder)))
        await keeper.run("Remember that my favorite color is green.", session="ada")
        later = await keeper.run("What is my favorite color?", session="ada")
        print(later.text)


if __name__ == "__main__":
    asyncio.run(main())
