"""The I/O mark: which methods a durable runtime must run outside its deterministic code."""

from collections.abc import Callable
from typing import Any


def io[F: Callable[..., Any]](function: F) -> F:
    """Mark a function or method as doing I/O.

    A durable runtime such as Temporal replays everything that is not marked, so it runs each
    marked method as an activity instead. Mark every method that reaches the network, the disk
    or another process. The mark is the attribute ``__ostro_io__``.
    """
    vars(function)["__ostro_io__"] = True
    return function


def is_io(function: Callable[..., Any]) -> bool:
    """Return whether ``function``, or the function behind a bound method, is marked as I/O."""
    return getattr(function, "__ostro_io__", False) is True
