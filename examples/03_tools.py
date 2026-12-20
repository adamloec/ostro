"""Tools: any function, async or plain, with what the caller gives it.

    ANTHROPIC_API_KEY=... uv run examples/03_tools.py

``@tool`` makes a tool of a function: its name names the tool, its docstring describes it, and
its annotated parameters are the arguments the model must give, validated before it runs. A
parameter named ``deps`` is not an argument: it receives what the run was given, such as a
database or the signed-in user. A plain function runs in a thread, so it blocks nothing. An
error a tool raises goes back to the model, which reads it and can try again.
"""

import asyncio
import os
import time
from dataclasses import dataclass
from typing import Annotated

from pydantic import Field

from ostro import Agent, tool
from ostro.providers import Anthropic


@dataclass
class Shop:
    """What the tools need from the caller: the shop's orders, and who is asking."""

    orders: dict[str, str]
    customer: str


@tool(timeout_seconds=10)
async def order_status(
    order: Annotated[str, Field(description="The order's id, such as ORD-0042.")],
    deps: Shop,
) -> str:
    """Get an order's status."""
    if order not in deps.orders:
        raise ValueError(f"No order {order!r}. An id is ORD- and four digits: 42 is ORD-0042.")
    return deps.orders[order]


@tool
def shipping_days(country: str) -> str:
    """Get how many days shipping to a country takes. It reads a slow table."""
    time.sleep(0.2)
    return {"france": "3", "japan": "7"}.get(country.lower(), "10")


async def main() -> None:
    """Ask about an order by a number the tool rejects, so the model fixes the id itself."""
    agent = Agent(
        provider=Anthropic(model="claude-opus-5-5", api_key=os.environ["ANTHROPIC_API_KEY"]),
        instructions="Answer with the tools. When a tool says its input is wrong, fix it.",
        tools=[order_status, shipping_days],
    )
    shop = Shop(orders={"ORD-0042": "Shipped to France yesterday."}, customer="ada")

    run = await agent.run("Where is my order 42, and when will it arrive?", deps=shop)

    print(run.text)


if __name__ == "__main__":
    asyncio.run(main())
