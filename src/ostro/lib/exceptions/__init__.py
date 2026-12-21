"""Every exception Ostro raises on purpose, under the one root ``OstroException``."""

from ostro.lib.exceptions.agent import ConflictError, LimitError, OutputError
from ostro.lib.exceptions.base import OstroException
from ostro.lib.exceptions.kernel import (
    ContextDisposedError,
    DependencyCycleError,
    PluginLoadError,
    PluginReloadError,
    ServiceConflictError,
    ServiceUnavailableError,
    UndeclaredServiceError,
)
from ostro.lib.exceptions.mcp import MCPError
from ostro.lib.exceptions.providers import ProviderError

__all__ = [
    "ConflictError",
    "ContextDisposedError",
    "DependencyCycleError",
    "LimitError",
    "MCPError",
    "OstroException",
    "OutputError",
    "PluginLoadError",
    "PluginReloadError",
    "ProviderError",
    "ServiceConflictError",
    "ServiceUnavailableError",
    "UndeclaredServiceError",
]
