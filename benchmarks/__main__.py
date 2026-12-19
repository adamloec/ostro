"""Run every framework on every task with one model, and compare them.

    uv run --group bench python -m benchmarks --model anthropic:claude-sonnet-5-5 --repeat 3

The model's API key comes from ``ANTHROPIC_API_KEY`` or ``OPENAI_API_KEY``. Each framework runs
the tasks one at a time, so rate limits and other runs do not skew durations.
"""

import argparse
import asyncio
import os
from functools import partial
from typing import Any, Literal, cast

from pydantic_evals.reporting import EvaluationReport, ReportCase

from benchmarks.frameworks import BaseFramework, Model, Ostro, PydanticAI
from benchmarks.tasks import dataset


def columns(cases: list[ReportCase[Any, Any, Any]]) -> str:
    """Return the averages over ``cases``: the share that passed, then each measure.

    A run passes when every check on its answer passes.
    """
    count = len(cases) or 1
    passed = sum(all(check.value for check in case.assertions.values()) for case in cases)
    measures = ["requests", "input_tokens", "output_tokens", "cost_usd"]
    values = [
        passed / count,
        *(sum(case.metrics.get(measure, 0) for case in cases) / count for measure in measures),
        sum(case.task_duration for case in cases) / count,
    ]
    formats = [".0%", ".1f", ".0f", ".0f", ".4f", ".2f"]
    return "".join(f"{value:>10{spec}}" for value, spec in zip(values, formats, strict=True))


def compare(reports: list[EvaluationReport[Any, Any, Any]]) -> None:
    """Print each task's averages for every framework, then every framework's over all tasks."""
    headings = ["passed", "requests", "in tok", "out tok", "cost $", "seconds"]
    print(f"{'task':<22}{'framework':<14}" + "".join(f"{heading:>10}" for heading in headings))
    names = sorted({case.source_case_name or case.name for r in reports for case in r.cases})
    for task in [*names, "all tasks"]:
        for report in reports:
            cases = [
                case
                for case in report.cases
                if task in ("all tasks", case.source_case_name or case.name)
            ]
            print(f"{task:<22}{report.name:<14}" + columns(cases))
        print()


async def main() -> None:
    """Parse the arguments, run each framework, and print the comparison."""
    os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
    frameworks: list[BaseFramework] = [Ostro(), PydanticAI()]
    parser = argparse.ArgumentParser(prog="benchmarks", description=__doc__)
    parser.add_argument("--model", required=True, help="vendor:model, such as openai:gpt-5.4-nano")
    parser.add_argument("--repeat", type=int, default=1, help="Runs of each task per framework.")
    parser.add_argument(
        "--framework",
        action="append",
        choices=[framework.name for framework in frameworks],
        help="A framework to run, given once for each. All of them when left out.",
    )
    parser.add_argument(
        "--details", action="store_true", help="Also print each framework's full report.",
    )
    arguments = parser.parse_args()
    vendor, _, name = arguments.model.partition(":")
    if vendor not in ("anthropic", "openai") or not name:
        parser.error("--model is vendor:model, with vendor anthropic or openai")
    key = os.environ.get(f"{vendor.upper()}_API_KEY", "")
    if not key:
        parser.error(f"Set {vendor.upper()}_API_KEY")
    model = Model(cast("Literal['anthropic', 'openai']", vendor), name, key)
    chosen = [f for f in frameworks if not arguments.framework or f.name in arguments.framework]
    tasks = dataset()
    reports: list[EvaluationReport[Any, Any, Any]] = []
    for framework in chosen:
        report = await tasks.evaluate(
            partial(framework.attempt, model),
            name=framework.name,
            repeat=arguments.repeat,
            max_concurrency=1,
            progress=False,
        )
        if arguments.details:
            report.print(include_output=True)
        reports.append(report)
    print(f"\n{arguments.model}, {arguments.repeat} run(s) of each task\n")
    compare(reports)


if __name__ == "__main__":
    asyncio.run(main())
