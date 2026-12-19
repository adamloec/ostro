"""Overhead: each framework's own cost, on the replies live runs kept, with no network.

A case's first live round keeps each framework's replies in ``recordings/``. Replaying them,
the time a run takes is the framework's own: building the agent, its tools and its history,
writing each request, reading each streamed reply, running the tools and checking the answer.
Three measures: the time per run in each suite, the time per run of each memory and volume
case, whose history and tool results grow, and throughput with many runs at once, each reply
held back as long as a model takes. Throughput uses the case with the most replies that every
framework's recording has the same number of, so each run waits as long.
"""

import asyncio
import json
import time
from collections.abc import Sequence
from dataclasses import replace

import httpx2

from benchmarks.cases import Case
from benchmarks.frameworks import BaseFramework, Model
from benchmarks.live import recording
from benchmarks.report import middle, table


class Player(httpx2.AsyncBaseTransport):
    """Answers each request with the next recorded reply, after ``delay_seconds``."""

    def __init__(self, bodies: Sequence[str], delay_seconds: float = 0) -> None:
        """Start from the first recorded reply."""
        self.bodies = iter(bodies)
        self.delay_seconds = delay_seconds

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        """Return the next reply as a stream of server-sent events."""
        if self.delay_seconds:
            await asyncio.sleep(self.delay_seconds)
        body = next(self.bodies).encode()
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=body)


async def replayed(
    framework: BaseFramework, case: Case, model: Model, bodies: list[str], delay: float = 0,
) -> float:
    """Run the case once on its recorded replies, and return how many seconds it took."""
    start = time.perf_counter()
    await framework.solve(case, replace(model, transport=Player(bodies, delay)))
    return time.perf_counter() - start


async def timed(
    framework: BaseFramework, case: Case, model: Model, bodies: list[str], runs: int,
) -> list[float]:
    """Return the seconds of ``runs`` replays of the case, after two to warm up."""
    for _ in range(2):
        await replayed(framework, case, model, bodies)
    return [await replayed(framework, case, model, bodies) for _ in range(runs)]


async def run(
    model: Model,
    frameworks: Sequence[BaseFramework],
    cases: Sequence[Case],
    runs: int,
    delay: float,
) -> str:
    """Replay every case every framework has replies for, and return the report in Markdown.

    Args:
        model: The model the replies were recorded from.
        frameworks: The frameworks to measure.
        cases: The cases to measure, of those with replies.
        runs: How many replays each time is taken over.
        delay: The seconds each reply is held back, in the throughput measure.
    """
    recorded = [
        case
        for case in cases
        if all(recording(model, framework, case).exists() for framework in frameworks)
    ]
    replies = {
        (framework.name, case.key): json.loads(recording(model, framework, case).read_text())
        for framework in frameworks
        for case in recorded
    }
    times: dict[tuple[str, str], list[float]] = {}
    for case in recorded:
        for framework in frameworks:
            bodies = replies[framework.name, case.key]
            times[framework.name, case.key] = await timed(framework, case, model, bodies, runs)
    suites = list(dict.fromkeys(case.suite for case in recorded))
    parts = [
        f"# Overhead on {model.label} replies",
        "",
        f"{len(recorded)} of {len(cases)} cases have replies from every framework; each time is "
        f"over {runs} replays. No network: a run's time is the framework's own.",
        "",
        "## Time per run, by suite",
        "",
    ]
    body = []
    for suite in suites:
        for framework in frameworks:
            pooled = [
                second
                for case in recorded
                if case.suite == suite
                for second in times[framework.name, case.key]
            ]
            body.append(
                [
                    suite,
                    framework.name,
                    f"{middle(pooled) * 1000:.2f}",
                    f"{middle(pooled, 0.9) * 1000:.2f}",
                    f"{1 / middle(pooled):,.0f}" if middle(pooled) else "",
                ],
            )
    parts.append(table(["suite", "framework", "median ms", "p90 ms", "runs/s on one core"], body))
    growing = [case for case in recorded if case.suite in ("memory", "volume")]
    if growing:
        parts += ["", "## Time per run as history and tool results grow", ""]
        parts.append(
            table(
                ["case", *[f"{framework.name} ms" for framework in frameworks]],
                [
                    [
                        case.key,
                        *[
                            f"{middle(times[framework.name, case.key]) * 1000:.2f}"
                            for framework in frameworks
                        ],
                    ]
                    for case in growing
                ],
            ),
        )
    even = [
        case
        for case in recorded
        if len({len(replies[framework.name, case.key]) for framework in frameworks}) == 1
    ]
    busiest = max(even, key=lambda case: len(replies[frameworks[0].name, case.key]), default=None)
    if busiest is not None:
        parts += [
            "",
            f"## Throughput: {busiest.key}, each reply held back {delay:.2f} s",
            "",
        ]
        body = []
        for count in (1, 10, 100, 1000):
            for framework in frameworks:
                bodies = replies[framework.name, busiest.key]
                start, cpu = time.perf_counter(), time.process_time()
                await asyncio.gather(
                    *[replayed(framework, busiest, model, bodies, delay) for _ in range(count)],
                )
                wall, used = time.perf_counter() - start, time.process_time() - cpu
                body.append(
                    [
                        str(count),
                        framework.name,
                        f"{count / wall:,.1f}",
                        f"{used / count * 1000:.2f}",
                        f"{wall:.2f}",
                    ],
                )
        parts.append(table(["at once", "framework", "runs/s", "cpu ms / run", "seconds"], body))
    return "\n".join(parts) + "\n"

