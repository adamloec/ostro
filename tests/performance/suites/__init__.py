"""The suites: each a module whose ``cases`` returns its tasks."""

from collections.abc import Sequence

from tests.performance.cases import Case
from tests.performance.suites import (
    basics,
    chains,
    memory,
    parallel,
    recovery,
    selection,
    streaming,
    structured,
    volume,
)


def cases(suites: Sequence[str] = ()) -> list[Case]:
    """Return every case of the suites named, or of every suite when none is."""
    every = [basics, selection, chains, parallel, structured, recovery, memory, volume, streaming]
    chosen = [
        suite for suite in every if not suites or suite.__name__.rsplit(".", 1)[-1] in suites
    ]
    return [case for suite in chosen for case in suite.cases()]


def names() -> list[str]:
    """Return every suite's name."""
    return [
        "basics",
        "selection",
        "chains",
        "parallel",
        "structured",
        "recovery",
        "memory",
        "volume",
        "streaming",
    ]
