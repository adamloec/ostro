"""Exceptions the plugin kernel raises."""

from typing import ClassVar

from ostro.lib.exceptions.base import OstroException


class ServiceUnavailableError(OstroException):
    """Nothing provides the service that was asked for."""

    code: ClassVar[str] = "service_unavailable"
    default_message: ClassVar[str] = "Nothing provides this service."


class ServiceConflictError(OstroException):
    """A service was provided where a provider already holds it."""

    code: ClassVar[str] = "service_conflict"
    default_message: ClassVar[str] = "Another provider already holds this service."


class UndeclaredServiceError(OstroException):
    """A plugin asked for a service it neither requires nor provides."""

    code: ClassVar[str] = "undeclared_service"
    default_message: ClassVar[str] = "The plugin asked for a service it does not require."


class DependencyCycleError(OstroException):
    """A plugin's requirements lead, through other plugins, back to a service it provides."""

    code: ClassVar[str] = "dependency_cycle"
    default_message: ClassVar[str] = "The plugin's requirements lead back to itself."


class ContextDisposedError(OstroException):
    """Something was registered through a context that is already disposed."""

    code: ClassVar[str] = "context_disposed"
    default_message: ClassVar[str] = "The context is disposed, so nothing more can register."


class PluginLoadError(OstroException):
    """A plugin's ``apply`` raised while it was being loaded."""

    code: ClassVar[str] = "plugin_load_failed"
    default_message: ClassVar[str] = "The plugin failed to apply."


class PluginReloadError(OstroException):
    """A plugin failed to reload, and its previous version is running again."""

    code: ClassVar[str] = "plugin_reload_failed"
    default_message: ClassVar[str] = "The plugin failed to reload; the previous version runs."
