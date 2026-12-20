"""Live: every framework on every case against the real API, measured.

Each case's frameworks run back to back and take turns going first, so a change in the API's
speed falls on each alike. Several cases run at once. Every run's requests pass through a
``Wire``, which notes when the first request leaves and when the first byte of a reply arrives,
and on a case's first round keeps each reply for ``overhead`` to replay.
"""

import asyncio
import json
import sys
import time
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import httpx2

from benchmarks.cases import Case
from benchmarks.frameworks import BaseFramework, Model


class Tee(httpx2.AsyncByteStream):
    """A reply's body as it streams, noted by the ``Wire`` it came through."""

    def __init__(self, inner: httpx2.AsyncByteStream, wire: Wire, keep: bool) -> None:
        """Wrap a reply's stream."""
        self.inner = inner
        self.wire = wire
        self.keep = keep

    async def __aiter__(self) -> AsyncIterator[bytes]:
        """Pass each piece on, noting the first byte's arrival and keeping the body if asked."""
        body = bytearray()
        async for piece in self.inner:
            if self.wire.first_byte is None:
                self.wire.first_byte = time.perf_counter() - self.wire.started
            if self.keep:
                body.extend(piece)
            yield piece
        if self.keep:
            self.wire.bodies.append(body.decode())

    async def aclose(self) -> None:
        """Close the reply's stream."""
        await self.inner.aclose()


class Wire(httpx2.AsyncBaseTransport):
    """The network, watched: when a run's first reply byte arrives, and each reply's body.

    Replies are asked for uncompressed, so a kept body is the text that arrived.

    Attributes:
        started: When the run began, by ``time.perf_counter``.
        first_request: Seconds from the start until the first request leaves: the framework's own
            work before the network.
        first_byte: Seconds from the start to the first byte of the first reply.
        bodies: The body of each successful reply, in order, when kept.
    """

    def __init__(self, keep: bool) -> None:
        """Open the network transport."""
        self.inner = httpx2.AsyncHTTPTransport()
        self.keep = keep
        self.started = time.perf_counter()
        self.first_request: float | None = None
        self.first_byte: float | None = None
        self.bodies: list[str] = []

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        """Send the request, and return its reply, watched as it streams."""
        if self.first_request is None:
            self.first_request = time.perf_counter() - self.started
        request.headers["accept-encoding"] = "identity"
        response = await self.inner.handle_async_request(request)
        kept = self.keep and response.status_code == 200
        assert isinstance(response.stream, httpx2.AsyncByteStream)
        return httpx2.Response(
            response.status_code,
            headers=response.headers,
            stream=Tee(response.stream, self, kept),
            extensions=response.extensions,
        )

    async def aclose(self) -> None:
        """Close the network transport."""
        await self.inner.aclose()


@dataclass
class Row:
    """One run of one case by one framework on one model.

    Attributes:
        model: The model, as vendor:id.
        suite: The case's suite.
        case: The case's name.
        framework: The framework's name.
        round: Which round of the case this was, from 0.
        passed: Whether every check passed.
        failed: The checks that did not pass.
        error: What ended the run, when something did.
        answer: The start of the answer.
        seconds: The run's time, start to answer.
        first_request: Seconds until the first request left.
        first_byte: Seconds to the first byte of the first reply.
        requests: Requests sent to the model.
        tool_calls: Calls to the case's own tools.
        input_tokens: Prompt tokens, cached ones included.
        cache_read_tokens: Prompt tokens read from the cache.
        output_tokens: Tokens written, thinking included.
        cost_usd: What the run cost, priced by Ostro's table.
    """

    model: str
    suite: str
    case: str
    framework: str
    round: int
    passed: bool = False
    failed: list[str] | None = None
    error: str = ""
    answer: str = ""
    seconds: float = 0.0
    first_request: float | None = None
    first_byte: float | None = None
    requests: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    cache_read_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


def recording(model: Model, framework: BaseFramework, case: Case) -> Path:
    """Return where one framework's replies to one case on one model are kept."""
    folder = Path(__file__).parent / "recordings" / model.vendor / model.name / framework.name
    return folder / f"{case.key}.json"


async def attempt(framework: BaseFramework, case: Case, model: Model, round_: int) -> Row:
    """Run the case once, check its answer, and return the run's row.

    A run that raises, or takes more than five minutes, is a failed row with its error. On a
    case's first round, a successful run's replies are kept, unless they already are.
    """
    path = recording(model, framework, case)
    wire = Wire(keep=round_ == 0 and not path.exists())
    row = Row(model.label, case.suite, case.name, framework.name, round_)
    try:
        async with asyncio.timeout(300):
            outcome = await framework.solve(case, replace(model, transport=wire))
    except Exception as error:
        row.error = f"{type(error).__name__}: {error}"[:400]
        row.seconds = time.perf_counter() - wire.started
        row.first_request, row.first_byte = wire.first_request, wire.first_byte
        return row
    row.seconds = time.perf_counter() - wire.started
    row.first_request, row.first_byte = wire.first_request, wire.first_byte
    row.failed = [check.name for check in case.checks if not check.passes(outcome.output)]
    row.passed = not row.failed
    row.answer = str(outcome.output)[:300]
    usage = outcome.usage
    row.requests, row.tool_calls = outcome.requests, outcome.tool_calls
    row.input_tokens = usage.input_tokens + usage.cache_read_tokens + usage.cache_write_tokens
    row.cache_read_tokens, row.output_tokens = usage.cache_read_tokens, usage.output_tokens
    row.cost_usd = model.price.cost(usage) if model.price is not None else 0.0
    if wire.keep and wire.bodies:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(wire.bodies, indent=1) + "\n")
    return row


async def pair(
    frameworks: Sequence[BaseFramework],
    case: Case,
    model: Model,
    round_: int,
    turn: int,
    gate: asyncio.Semaphore,
) -> list[Row]:
    """Run every framework on the case, one after another, from the one whose ``turn`` it is."""
    async with gate:
        first = turn % len(frameworks)
        order = [*frameworks[first:], *frameworks[:first]]
        return [await attempt(framework, case, model, round_) for framework in order]


async def run(
    models: Sequence[Model],
    frameworks: Sequence[BaseFramework],
    cases: Sequence[Case],
    rounds: int,
    concurrency: int,
) -> list[Row]:
    """Run every framework on every case and model, ``rounds`` times, and return every row.

    Args:
        models: The models to run on.
        frameworks: The frameworks to compare.
        cases: The cases to run.
        rounds: How many times each case runs on each model.
        concurrency: How many pairs run at once.
    """
    gate = asyncio.Semaphore(concurrency)
    jobs = [
        pair(frameworks, case, model, round_, index + round_, gate)
        for round_ in range(rounds)
        for model in models
        for index, case in enumerate(cases)
    ]
    rows: list[Row] = []
    done = 0
    for finished in asyncio.as_completed(jobs):
        rows.extend(await finished)
        done += 1
        if done % 10 == 0 or done == len(jobs):
            print(f"  {done}/{len(jobs)} pairs", file=sys.stderr, flush=True)
    return rows
