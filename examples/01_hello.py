"""Hello: an agent is a provider, the model it asks for, and instructions.

    ANTHROPIC_API_KEY=... uv run examples/01_hello.py

Ostro never reads a key from the environment itself: the caller passes it, as here.
"""

import asyncio
import os

from ostro import Agent
from ostro.providers import Anthropic


async def main() -> None:
    """Ask one question and print the answer, the tokens it took and what it cost."""
    agent = Agent(
        provider=Anthropic(model="claude-opus-5-5", api_key=os.environ["ANTHROPIC_API_KEY"]),
        instructions="Answer in one short sentence.",
    )

    run = await agent.run("Why is the sky blue?")

    print(run.text)
    print(f"{run.usage.total} tokens, ${run.usage.cost_usd or 0:.5f}")


if __name__ == "__main__":
    asyncio.run(main())
