"""Settings and limits: how hard the model works, and how far a run may go.

    ANTHROPIC_API_KEY=... uv run examples/06_settings_and_limits.py

``Settings`` shape each reply: effort, a token limit, sampling, readable thinking, stop
sequences and prompt caching. A setting goes only to a provider that lists the capability it
needs, so one agent definition works on any of them. Limits shape the run: ``max_turns`` caps
its replies, ``token_budget`` and ``cost_budget_usd`` stop it with ``LimitError``, and
``compact_at_tokens`` compacts a long conversation, natively where the provider can.
"""

import asyncio
import os

from ostro import Agent
from ostro.lib.exceptions import LimitError
from ostro.messages import Text, Thinking
from ostro.providers import Anthropic, Capability, Effort, Settings


async def main() -> None:
    """Run with high effort and readable thinking, then once more past a tiny budget."""
    provider = Anthropic(model="claude-opus-5-5", api_key=os.environ["ANTHROPIC_API_KEY"])
    print(f"Anthropic does natively: {', '.join(sorted(provider.capabilities))}")
    print(f"Compacts natively: {Capability.COMPACTION in provider.capabilities}")
    agent = Agent(
        provider=provider,
        settings=Settings(effort=Effort.HIGH, show_thinking=True, cache=True),
        max_turns=10,
        cost_budget_usd=0.50,
        compact_at_tokens=150_000,
    )

    async for piece in agent.stream("Is 1,001 prime? Answer yes or no, then why, briefly."):
        match piece:
            case Thinking():
                print(f"\033[2m{piece.text}\033[0m", end="", flush=True)
            case Text():
                print(piece.text, end="", flush=True)
    print()

    frugal = agent.model_copy(update={"token_budget": 10})
    try:
        await frugal.run("Say hi.")
    except LimitError as error:
        print(f"Stopped: {error}")


if __name__ == "__main__":
    asyncio.run(main())
