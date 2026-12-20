"""Suites: Ostro gets each task right on each reference model.

Each case's replies replay from its cassette, so the test is offline, and it also checks that
the requests Ostro sends have not changed. With ``OSTRO_RECORD=1`` and the API keys, every case
runs live and is recorded again: that is how Ostro's accuracy on these tasks is measured. A case
a model got wrong when it was recorded is an expected failure until a recording gets it right.
"""

from typing import ClassVar

import pytest

from tests.performance import suites


class Missed:
    """The cases each reference model got wrong when they were last recorded.

    Attributes:
        cases: Each one's vendor and case key.
    """

    cases: ClassVar[frozenset[tuple[str, str]]] = frozenset(
        {
            ("openai", "chains.dana_skip_level"),
            ("openai", "parallel.total_headphones"),
            ("openai", "structured.reykjavik_weather"),
            ("openai", "volume.search_full"),
        },
    )


@pytest.mark.parametrize("case", suites.cases(), ids=lambda case: case.key)
async def test_the_answer_passes_every_check(case, vendor, solve, request):
    if (vendor, case.key) in Missed.cases:
        request.applymarker(pytest.mark.xfail(reason="missed when recorded", strict=True))

    run = await solve(case)

    assert [check for check in case.checks if not check.passes(run.output)] == []
