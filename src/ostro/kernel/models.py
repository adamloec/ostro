"""Kernel models: the empty plugin configuration, plugin lifecycle states and generations."""

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from pydantic import BaseModel

if TYPE_CHECKING:
    from ostro.kernel.context import Context


class NoConfig(BaseModel):
    """The configuration of a plugin that takes none: ``BasePlugin[NoConfig]``."""


class PluginState(StrEnum):
    """Where a loaded plugin is in its lifecycle."""

    PENDING = "pending"
    ACTIVE = "active"
    FAILED = "failed"
    UNLOADED = "unloaded"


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
