"""Providers: the same agent on Anthropic, OpenAI, and any OpenAI-compatible server.

    ANTHROPIC_API_KEY=... OPENAI_API_KEY=... uv run examples/07_providers.py

A provider holds its model and key, and speaks its API over raw HTTP: no vendor SDK.
``OpenAI`` is the Responses API, run statelessly; ``OpenAIChat`` is Chat Completions, which most
other servers copy, so pointing its ``base_url`` at Ollama, vLLM, OpenRouter or a gateway is all
it takes to use them.
"""

import asyncio
import os

from ostro import Agent, tool
from ostro.providers import Anthropic, BaseProvider, OpenAI, OpenAIChat


@tool
async def exchange_rate(base: str, quote: str) -> str:
    """Get how many units of the quote currency one unit of the base buys, by ISO code."""
    return {("EUR", "USD"): "1.08", ("USD", "JPY"): "151.2"}.get((base, quote), "unknown")


async def main() -> None:
    """Ask each provider the same question with the same tool."""
    providers: list[BaseProvider] = [
        Anthropic(model="claude-opus-5-5", api_key=os.environ["ANTHROPIC_API_KEY"]),
        OpenAI(model="gpt-6-luna", api_key=os.environ["OPENAI_API_KEY"]),
        OpenAIChat(
            model="gpt-4.1-mini",
            api_key=os.environ["OPENAI_API_KEY"],
            base_url="https://api.openai.com/v1",
        ),
    ]
    for provider in providers:
        agent = Agent(provider=provider, tools=[exchange_rate])
        run = await agent.run("How many US dollars is 250 euros? One sentence.")
        print(f"{type(provider).__name__} ({provider.model}): {run.text}")


if __name__ == "__main__":
    asyncio.run(main())
