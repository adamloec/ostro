"""Overhead: each framework's own cost, on recorded replies instead of the network.

Each framework's replies to each task are recorded once, from the real API, and kept in
``recordings/``. Every run after that replays them, so the time a run takes is the framework's
own, or the framework's plus a delay set to stand in for the model. Three measures:

- time per run: runs one after another, the median and the slowest tenth;
- throughput: many runs at once, each reply delayed like a model's, in runs a second and CPU time
  a run;
- history: the time per run after an earlier conversation of growing length.
"""

import asyncio
import json
import statistics
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx2

from benchmarks.frameworks import BaseFramework, Model
from benchmarks.tasks import Task, dataset


class Recorder(httpx2.AsyncBaseTransport):
    """Sends each request to the real API and keeps the body of each reply that succeeded."""

    def __init__(self) -> None:
        """Open the network transport."""
        self.inner = httpx2.AsyncHTTPTransport()
        self.bodies: list[str] = []

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        """Send the request, and return the reply after keeping its body."""
        response = await self.inner.handle_async_request(request)
        body = await response.aread()
        if response.status_code == 200:
            self.bodies.append(body.decode())
        kind = response.headers.get("content-type", "text/event-stream")
        return httpx2.Response(response.status_code, headers={"content-type": kind}, content=body)

    async def aclose(self) -> None:
        """Close the network transport."""
        await self.inner.aclose()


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


def recording(model: Model, framework: BaseFramework, task: str) -> Path:
    """Return where one framework's replies to one task on one model are kept."""
    folder = Path(__file__).parent / "recordings" / model.vendor / model.name / framework.name
    return folder / f"{task}.json"


async def recorded(model: Model, framework: BaseFramework, name: str, task: Task) -> list[str]:
    """Return the framework's recorded replies to the task, recording them first if missing.

    Raises:
        ValueError: The replies are missing and there is no API key to record them with.
    """
    path = recording(model, framework, name)
    if not path.exists():
        if not model.api_key:
            raise ValueError(f"{path} is missing; set the API key to record it")
        print(f"recording {framework.name} on {name}")
        recorder = Recorder()
        await framework.solve(task, replace(model, transport=recorder))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(recorder.bodies, indent=1) + "\n")
    return json.loads(path.read_text())


async def replayed(
    framework: BaseFramework,
    task: Task,
    model: Model,
    bodies: list[str],
    *,
    delay_seconds: float = 0,
    history: Sequence[Any] = (),
) -> float:
    """Run the task once on replayed replies, and return how many seconds it took."""
    start = time.perf_counter()
    player = Player(bodies, delay_seconds)
    await framework.solve(task, replace(model, transport=player), history)
    return time.perf_counter() - start


async def run(model: Model, frameworks: Sequence[BaseFramework], runs: int, delay: float) -> None:
    """Record what is missing, then print the three measures for every framework.

    Args:
        model: The model the replies were recorded from.
        frameworks: The frameworks to measure.
        runs: How many runs each time per run is measured over.
        delay: The seconds each reply waits before it comes back, in the throughput measure.
    """
    tasks = {case.name or "": case.inputs for case in dataset().cases}
    replies = {
        (framework.name, name): await recorded(model, framework, name, task)
        for framework in frameworks
        for name, task in tasks.items()
    }
    print(f"\nreplayed {model.vendor}:{model.name} replies, no network\n")
    print(f"time per run, over {runs} runs, in ms")
    print(f"{'task':<22}{'framework':<14}{'median':>10}{'p90':>10}")
    for name, task in tasks.items():
        for framework in frameworks:
            bodies = replies[framework.name, name]
            for _ in range(5):
                await replayed(framework, task, model, bodies)
            times = sorted([await replayed(framework, task, model, bodies) for _ in range(runs)])
            median, slow = statistics.median(times), times[int(len(times) * 0.9)]
            print(f"{name:<22}{framework.name:<14}{median * 1000:>10.2f}{slow * 1000:>10.2f}")
    task = tasks["two_steps"]
    print(f"\nthroughput: two_steps, each reply {delay:.2f} s")
    print(f"{'at once':<10}{'framework':<14}{'runs/s':>10}{'cpu ms/run':>12}{'seconds':>10}")
    for count in (1, 10, 100, 1000):
        for framework in frameworks:
            bodies = replies[framework.name, "two_steps"]
            start, cpu = time.perf_counter(), time.process_time()
            runs_at_once = [
                replayed(framework, task, model, bodies, delay_seconds=delay) for _ in range(count)
            ]
            await asyncio.gather(*runs_at_once)
            wall, used = time.perf_counter() - start, time.process_time() - cpu
            print(
                f"{count:<10}{framework.name:<14}{count / wall:>10.1f}"
                f"{used / count * 1000:>12.2f}{wall:>10.2f}",
            )
    print(f"\nhistory: two_steps after an earlier conversation, median of {runs} runs, in ms")
    print(f"{'messages':<10}{'framework':<14}{'median':>10}")
    for length in (0, 10, 100, 1000):
        for framework in frameworks:
            bodies = replies[framework.name, "two_steps"]
            history = framework.conversation(length)
            times = [
                await replayed(framework, task, model, bodies, history=history)
                for _ in range(runs)
            ]
            print(f"{length:<10}{framework.name:<14}{statistics.median(times) * 1000:>10.2f}")
