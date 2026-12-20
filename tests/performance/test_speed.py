"""Speed: the time Ostro spends of its own on a run, with the model's replies replayed.

A replayed cassette takes the network and the model out of a run, so what is left is Ostro's
own work: building each prompt, writing each request, reading each streamed reply, and running
the tools. Each case of a suite is replayed a few times, and the middle time of its slowest case
must stay under the ceiling, set well above what Ostro takes so that only a real slowdown fails.
"""

import os
import statistics
import time
from typing import ClassVar

import pytest

from tests.performance import suites


class Speed:
    """How the speed test runs.

    Attributes:
        rounds: How many times each case is replayed.
        ceiling_seconds: The most a run's own time may take, at the middle of its rounds.
    """

    rounds: ClassVar[int] = 5
    ceiling_seconds: ClassVar[float] = 0.025


@pytest.mark.parametrize("suite", suites.names())
async def test_a_run_takes_little_time_of_its_own(suite, vendor, solve):
    if os.environ.get("OSTRO_RECORD"):
        pytest.skip("It replays cassettes, and records none")
    slowest = 0.0

    for case in suites.cases([suite]):
        took = []
        for _ in range(Speed.rounds):
            started = time.perf_counter()
            await solve(case)
            took.append(time.perf_counter() - started)
        slowest = max(slowest, statistics.median(took))

    assert slowest < Speed.ceiling_seconds
