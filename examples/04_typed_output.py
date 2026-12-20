"""Typed output: the answer is a pydantic model, not text.

    ANTHROPIC_API_KEY=... uv run examples/04_typed_output.py

Give the agent ``output``, and ``run.output`` is that type. A provider that can hold the model
to a schema is asked to; every answer is validated, and one that does not fit goes back to the
model with the error until it does, within ``max_turns``.
"""

import asyncio
import os

from pydantic import BaseModel, Field

from ostro import Agent
from ostro.providers import Anthropic


class Invoice(BaseModel):
    """An invoice, as read from its text."""

    vendor: str
    total_usd: float = Field(description="The amount due, in US dollars.")
    items: list[str] = Field(description="What was bought, one entry per line item.")


async def main() -> None:
    """Read an invoice out of plain text into an ``Invoice``."""
    agent = Agent[Invoice](
        provider=Anthropic(model="claude-opus-5-5", api_key=os.environ["ANTHROPIC_API_KEY"]),
        instructions="Read the invoice the user pastes.",
        output=Invoice,
    )

    run = await agent.run(
        "ACME Supplies. 2 boxes of paper, $40. 1 stapler, $12.50. Shipping $5. Due: $57.50.",
    )

    invoice = run.output
    print(f"{invoice.vendor}: ${invoice.total_usd:.2f} for {', '.join(invoice.items)}")


if __name__ == "__main__":
    asyncio.run(main())
