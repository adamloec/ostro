"""Generations: the published sets of running plugins that runs read from."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ostro.kernel.context import Context


@dataclass(slots=True, eq=False)
class Generation:
    """A published set of running plugins that runs read services and handlers from.

    The kernel publishes a new one each time the set of running plugins changes. A run keeps
    the generation it opened with, so plugins that stop while it is open stay alive for it.

    Attributes:
        number: One more than the generation before it.
        contexts: The running plugins' contexts, in load order.
        runs: How many open runs hold it.
    """

    number: int
    contexts: tuple[Context, ...]
    runs: int = 0
