"""Kernel bases: the plugin every capability extends, the three kinds of event, the I/O mark."""

import types
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, ClassVar, get_args, get_origin

from pydantic import BaseModel

from ostro.kernel.models import NoConfig, PluginState

if TYPE_CHECKING:
    from ostro.kernel.context import Context


class BasePlugin[C: BaseModel](ABC):
    """Base for every Ostro plugin.

    ``Kernel.load`` makes the instance and hands it back, and the kernel keeps its lifecycle on
    it. The kernel calls ``apply`` once every service in ``requires`` is provided, and again
    each time the plugin restarts. The plugin stops when one of those services goes away, when
    it reloads, and when it unloads; everything it registered is undone once no open run
    still uses it. A plugin does not override ``__init__``: per-activation state is set in
    ``apply``.

    ``requires`` and ``provides`` are the plugin's dependency graph. The kernel reads them
    before running anything, so it starts plugins in order, refuses a dependency cycle, and
    knows which plugins to restart around a reload.

    Attributes:
        requires: Service classes the plugin reads through ``ctx.get``. Asking for a kernel
            service missing from this tuple is refused.
        provides: Service classes the plugin provides in ``apply``. Providing anything else is
            refused, and so is not providing all of them.
        config: The validated configuration.
        state: Where the plugin is in its lifecycle.
        error: Why the last activation failed, while ``state`` is ``FAILED``.
        context: The plugin's context while it is running.
    """

    requires: ClassVar[tuple[type, ...]] = ()
    provides: ClassVar[tuple[type, ...]] = ()

    def __init__(self, config: C) -> None:
        self.config = config
        self.state = PluginState.PENDING
        self.error: Exception | None = None
        self.context: Context | None = None

    @abstractmethod
    async def apply(self, ctx: Context, config: C) -> None:
        """Register this plugin's services, handlers and cleanups.

        Every service in ``provides`` is provided here, before ``apply`` returns. A raised
        exception undoes whatever was registered.

        Args:
            ctx: The plugin's own context.
            config: The validated configuration.
        """

    @classmethod
    def config_model(cls) -> type[BaseModel]:
        """Return the model the plugin's configuration validates against.

        It is the model type argument given to ``BasePlugin``, or to a generic plugin base
        derived from it. A plugin that gives none takes ``NoConfig``.
        """
        for klass in cls.__mro__:
            for base in types.get_original_bases(klass):
                origin, arguments = get_origin(base), get_args(base)
                if not (isinstance(origin, type) and issubclass(origin, BasePlugin) and arguments):
                    continue
                if isinstance(arguments[0], type) and issubclass(arguments[0], BaseModel):
                    return arguments[0]
        return NoConfig


class Signal:
    """Base for an event that every listener hears, in the order they registered."""


class Call[R]:
    """Base for an event that a core handles and wrappers surround.

    ``R`` is what the core returns. A wrapper receives the event and ``proceed``. It may pass a
    changed event to ``proceed``, answer without calling it, or change what comes back. The
    first wrapper registered is the outermost.
    """


class Query[R]:
    """Base for an event answered by the first responder that returns something other than None.

    ``R`` is the type of the answer. Responders are asked in the order they registered.
    """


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
