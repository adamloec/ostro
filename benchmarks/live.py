"""Live: every framework on every task against the real API, scored and compared.

Each round runs every framework on every task, one task at a time, and the frameworks take
turns going first, so a change in the API's speed during the run falls on each of them alike.
"""

from collections.abc import Sequence
from functools import partial
from typing import Any

from pydantic_evals.reporting import ReportCase

from benchmarks.frameworks import BaseFramework, Model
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


def compare(runs: dict[str, list[ReportCase[Any, Any, Any]]]) -> None:
    """Print each task's averages for every framework, then every framework's over all tasks.

    Args:
        runs: Every run of every task, by the framework that ran it.
    """
    headings = ["passed", "requests", "in tok", "out tok", "cost $", "seconds"]
    print(f"{'task':<22}{'framework':<14}" + "".join(f"{heading:>10}" for heading in headings))
    names = sorted({case.name for cases in runs.values() for case in cases})
    for task in [*names, "all tasks"]:
        for framework, cases in runs.items():
            chosen = [case for case in cases if task in ("all tasks", case.name)]
            print(f"{task:<22}{framework:<14}" + columns(chosen))
        print()


async def run(
    model: Model, frameworks: Sequence[BaseFramework], repeat: int, details: bool,
) -> None:
    """Run ``repeat`` rounds, then print the comparison.

    Args:
        model: The model every framework runs on.
        frameworks: The frameworks to compare.
        repeat: How many rounds: runs of each task.
        details: Whether to also print each framework's full report of each round.
    """
    tasks = dataset()
    runs: dict[str, list[ReportCase[Any, Any, Any]]] = {f.name: [] for f in frameworks}
    for round_ in range(repeat):
        for framework in frameworks if round_ % 2 == 0 else reversed(frameworks):
            report = await tasks.evaluate(
                partial(framework.attempt, model),
                name=framework.name,
                max_concurrency=1,
                progress=False,
            )
            if details:
                report.print(include_output=True)
            runs[framework.name].extend(report.cases)
    print(f"\n{model.vendor}:{model.name}, {repeat} run(s) of each task\n")
    compare(runs)
