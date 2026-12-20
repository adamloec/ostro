"""Compare agent frameworks: live against the real API, or their own overhead on kept replies.

    uv run --group bench python -m benchmarks live --model anthropic:claude-haiku-5-5 \
        --model openai:gpt-5.4-nano --rounds 3
    uv run --group bench python -m benchmarks overhead --model anthropic:claude-haiku-5-5

Each model's API key comes from ``ANTHROPIC_API_KEY`` or ``OPENAI_API_KEY``. ``live`` writes its
report and raw rows to ``results/``, and keeps each case's replies the first time it runs it;
``overhead`` replays those, with no network and no key.
"""

import argparse
import asyncio
import os
import sys
import time
from typing import Literal, cast

from benchmarks import live, overhead, report
from benchmarks.frameworks import BaseFramework, Model, Ostro, PydanticAI, TunedPydanticAI
from benchmarks.frameworks.levers import (
    Adaptive,
    LowEffort,
    NoThinking,
    Parallel,
    Retrying,
    Searched,
)
from benchmarks.suites import cases, names


def model_of(given: str, parser: argparse.ArgumentParser, *, keyed: bool) -> Model:
    """Return the model ``vendor:id`` names, with its key when ``keyed``."""
    vendor, _, name = given.partition(":")
    if vendor not in ("anthropic", "openai") or not name:
        parser.error(f"{given}: a model is vendor:id, with vendor anthropic or openai")
    key = os.environ.get(f"{vendor.upper()}_API_KEY", "")
    if keyed and not key:
        parser.error(f"Set {vendor.upper()}_API_KEY for {given}")
    return Model(cast("Literal['anthropic', 'openai']", vendor), name, key or "replayed")


async def main() -> None:
    """Parse the arguments and run the comparison asked for."""
    os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
    frameworks: list[BaseFramework] = [Ostro(), PydanticAI(), TunedPydanticAI()]
    levers: list[BaseFramework] = [
        LowEffort(), Adaptive(), NoThinking(), Retrying(), Parallel(), Searched(),
    ]
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument(
        "--framework",
        action="append",
        choices=[framework.name for framework in [*frameworks, *levers]],
        help="A framework, or an Ostro lever, to run, given once for each. Every framework, and "
        "no lever, when left out.",
    )
    shared.add_argument(
        "--suite",
        action="append",
        choices=names(),
        help="A suite to run, given once for each. All of them when left out.",
    )
    parser = argparse.ArgumentParser(prog="benchmarks", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    running = commands.add_parser("live", parents=[shared], help="Run against the real APIs.")
    running.add_argument(
        "--model", action="append", required=True, help="vendor:id, given once for each model.",
    )
    running.add_argument("--rounds", type=int, default=1, help="Runs of each case on each model.")
    running.add_argument("--concurrency", type=int, default=6, help="Pairs run at once.")
    running.add_argument("--label", default="", help="Added to the report's file name.")
    measuring = commands.add_parser(
        "overhead", parents=[shared], help="Measure each framework's own cost on kept replies.",
    )
    measuring.add_argument("--model", required=True, help="vendor:id whose kept replies to use.")
    measuring.add_argument("--runs", type=int, default=20, help="Replays each time is over.")
    measuring.add_argument(
        "--delay", type=float, default=0.5, help="Seconds each reply waits, for throughput.",
    )
    arguments = parser.parse_args()
    named = arguments.framework or [framework.name for framework in frameworks]
    chosen = [framework for framework in [*frameworks, *levers] if framework.name in named]
    selected = cases(arguments.suite or ())
    if arguments.command == "overhead":
        model = model_of(arguments.model, parser, keyed=False)
        found = await overhead.run(model, chosen, selected, arguments.runs, arguments.delay)
        print(found)
        saved = report.keep(found, f"overhead-{model.vendor}-{model.name}")
        print(f"Saved {saved}.", file=sys.stderr)
        return
    models = [model_of(given, parser, keyed=True) for given in arguments.model]
    started, clock = report.now(), time.perf_counter()
    total = len(selected) * len(models) * arguments.rounds
    print(
        f"{total} pairs: {len(selected)} cases, {len(models)} models, {arguments.rounds} rounds",
        file=sys.stderr,
    )
    rows = await live.run(models, chosen, selected, arguments.rounds, arguments.concurrency)
    meta = {
        "started": started,
        "minutes": (time.perf_counter() - clock) / 60,
        "label": arguments.label,
        "models": [model.label for model in models],
        "frameworks": [framework.name for framework in chosen],
        "suites": list(dict.fromkeys(case.suite for case in selected)),
        "cases": len(selected),
        "rounds": arguments.rounds,
        "concurrency": arguments.concurrency,
        "versions": report.versions(),
    }
    saved = report.save(rows, meta)
    print(saved.read_text())
    print(f"Saved {saved} and its rows beside it.", file=sys.stderr)


if __name__ == "__main__":
    asyncio.run(main())
