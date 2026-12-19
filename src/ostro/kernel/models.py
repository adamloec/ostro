"""Kernel models: the empty plugin configuration and the plugin lifecycle states."""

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
