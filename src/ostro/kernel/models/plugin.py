"""Plugin models: the empty configuration, and where a loaded plugin is in its lifecycle."""

from enum import StrEnum

from pydantic import BaseModel


class NoConfig(BaseModel):
    """The configuration of a plugin that takes none: ``BasePlugin[NoConfig]``."""


class PluginState(StrEnum):
    """Where a loaded plugin is in its lifecycle."""

    PENDING = "pending"
    ACTIVE = "active"
    FAILED = "failed"
    UNLOADED = "unloaded"
