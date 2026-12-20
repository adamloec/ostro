"""Plugins — the base every capability extends, its settings and lifecycle, and the I/O mark."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from enum import StrEnum
from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import BaseModel, ConfigDict, PrivateAttr

from ostro.lib.exceptions import ServiceUnavailableError

if TYPE_CHECKING:
    from ostro.kernel.context import Context


class PluginState(StrEnum):
    """Where a loaded plugin is in its lifecycle."""

    PENDING = "pending"
    ACTIVE = "active"
    FAILED = "failed"
    UNLOADED = "unloaded"


class BasePlugin(BaseModel, ABC):
    """Base for every Ostro plugin.

    A plugin's fields are its settings, validated when it is made, as in
    ``ResultLimits(max_chars=2_000)``. Name it in an agent's ``plugins``, or a run's, and each run
    applies a copy of it in a scope of its own, undone when the run ends. Load it into a kernel
    with ``Kernel.load``, and it applies once for every run in that kernel, and reloads live.

    In a kernel, ``apply`` runs once every service in ``requires`` is provided, and again each
    time the plugin restarts. The plugin stops when one of those services goes away, when it
    reloads, and when it unloads; everything it registered is undone once no open run still uses
    it. A plugin does not override ``__init__``: state an activation keeps is a private
    attribute, set in ``apply``.

    ``requires`` and ``provides`` are the plugin's dependency graph. The kernel reads them
    before running anything, so it starts plugins in order, refuses a dependency cycle, and
    knows which plugins to restart around a reload.

    Plugins are equal only to themselves, so two made with the same settings are two plugins.

    Attributes:
        requires: Service classes the plugin reads through ``ctx.get``. Asking for a kernel
            service missing from this tuple is refused.
        provides: Service classes the plugin provides in ``apply``. Providing anything else is
            refused, and so is not providing all of them.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    requires: ClassVar[tuple[type, ...]] = ()
    provides: ClassVar[tuple[type, ...]] = ()

    _state: PluginState = PrivateAttr(default=PluginState.PENDING)
    _error: Exception | None = PrivateAttr(default=None)
    _context: Context | None = PrivateAttr(default=None)

    @property
    def state(self) -> PluginState:
        """Where the plugin is in its lifecycle in the kernel it is loaded into."""
        return self._state

    @abstractmethod
    async def apply(self, ctx: Context) -> None:
        """Register this plugin's services, handlers and cleanups.

        Every service in ``provides`` is provided here, before ``apply`` returns. A raised
        exception undoes whatever was registered.

        Args:
            ctx: The plugin's own context.
        """

    async def activate(self, ctx: Context) -> None:
        """Apply the plugin in ``ctx``, and check that it provided every service it lists.

        Raises:
            ServiceUnavailableError: It did not provide a service in ``provides``.
        """
        await self.apply(ctx)
        absent = [service.__name__ for service in self.provides if service not in ctx._services]
        if absent:
            name = type(self).__qualname__
            raise ServiceUnavailableError(
                f"{name} did not provide {', '.join(absent)}",
                context={"plugin": name, "services": absent},
            )

    def become(self, other: BasePlugin) -> None:
        """Take ``other``'s class and settings in place, keeping this plugin's lifecycle.

        It is how a reload swaps edited code in, so the caller's reference stays the plugin.
        """
        object.__setattr__(self, "__class__", type(other))
        object.__setattr__(self, "__dict__", dict(other.__dict__))
        object.__setattr__(self, "__pydantic_fields_set__", set(other.model_fields_set))

    def __eq__(self, other: object) -> bool:
        """Return whether ``other`` is this very plugin."""
        return self is other

    def __hash__(self) -> int:
        """Hash by identity, as plugins compare."""
        return id(self)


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
