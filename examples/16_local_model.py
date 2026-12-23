"""A local model: an agent powered by an open model that runs on this machine, with vLLM.

    uv run --no-dev --extra vllm examples/16_local_model.py
    uv run --no-dev --extra vllm examples/16_local_model.py mlx-community/Qwen3.8-27B-4bit

It needs a Mac with Apple silicon, or Linux with an NVIDIA GPU. The first time, it downloads the
model, a few gigabytes. On Linux, name a model that is not made for a
Mac, such as Qwen/Qwen3.5-4B.
"""

import asyncio
import sys

from ostro import Agent, Text, tool
from ostro.providers import VLLM, Settings


@tool
async def order_status(order: str) -> str:
    """Look up where an order is."""
    return f"Order {order} left Reno on Tuesday and arrives Friday."


async def main() -> None:
    """Get the model ready, saying how far it is, then ask it something."""
    model = VLLM(
        model=sys.argv[1] if len(sys.argv) > 1 else "mlx-community/Qwen3.5-4B-MLX-4bit",
        context_window=16_384,
        thinking=False,
    )
    async for step in model.download():
        print(f"\rDownloading {step.done_bytes / step.total_bytes:.0%}", end="", flush=True)
    print("\nLoading the model")
    await model.start()

    agent = Agent(provider=model, settings=Settings(temperature=0.7), tools=[order_status])
    async for part in agent.stream("When does order 81 arrive?"):
        if isinstance(part, Text):
            print(part.text, end="", flush=True)
    print()
    await model.stop()


if __name__ == "__main__":
    asyncio.run(main())
