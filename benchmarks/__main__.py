"""Compare agent frameworks: live, against the real API, or their overhead, on recorded replies.

    uv run --group bench python -m benchmarks live --model anthropic:claude-sonnet-5-5 --repeat 3
    uv run --group bench python -m benchmarks overhead --model anthropic:claude-sonnet-5-5

The model's API key comes from ``ANTHROPIC_API_KEY`` or ``OPENAI_API_KEY``. ``overhead`` needs
it only to record replies it does not have yet.
"""

import argparse
import asyncio
import os
from typing import Literal, cast

from benchmarks import live, overhead
from benchmarks.frameworks import BaseFramework, Model, Ostro, PydanticAI


async def main() -> None:
    """Parse the arguments and run the comparison asked for."""
    os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
    frameworks: list[BaseFramework] = [Ostro(), PydanticAI()]
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--model", required=True, help="vendor:model, such as openai:gpt-5.4-nano")
    shared.add_argument(
        "--framework",
        action="append",
        choices=[framework.name for framework in frameworks],
        help="A framework to run, given once for each. All of them when left out.",
    )
    parser = argparse.ArgumentParser(prog="benchmarks", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    running = commands.add_parser("live", parents=[shared], help="Run against the real API.")
    running.add_argument("--repeat", type=int, default=1, help="Rounds: runs of each task.")
    running.add_argument(
        "--details", action="store_true", help="Also print each framework's full reports.",
    )
    measuring = commands.add_parser(
        "overhead", parents=[shared], help="Measure each framework's own cost on recorded replies.",
    )
    measuring.add_argument("--runs", type=int, default=200, help="Runs each time is taken over.")
    measuring.add_argument(
        "--delay", type=float, default=0.5, help="Seconds each reply waits, for throughput.",
    )
    arguments = parser.parse_args()
    vendor, _, name = arguments.model.partition(":")
    if vendor not in ("anthropic", "openai") or not name:
        parser.error("--model is vendor:model, with vendor anthropic or openai")
    key = os.environ.get(f"{vendor.upper()}_API_KEY", "")
    if arguments.command == "live" and not key:
        parser.error(f"Set {vendor.upper()}_API_KEY")
    model = Model(cast("Literal['anthropic', 'openai']", vendor), name, key)
    chosen = [f for f in frameworks if not arguments.framework or f.name in arguments.framework]
    if arguments.command == "live":
        await live.run(model, chosen, arguments.repeat, arguments.details)
    else:
        await overhead.run(model, chosen, arguments.runs, arguments.delay)


if __name__ == "__main__":
    asyncio.run(main())
