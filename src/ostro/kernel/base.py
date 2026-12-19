"""Kernel bases: the plugin every capability extends, and the three kinds of event."""

from __future__ import annotations

import types
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar, get_args, get_origin

from pydantic import BaseModel

from ostro.kernel.models import NoConfig, PluginState

if TYPE_CHECKING:
    from ostro.kernel.context import Context


class BasePlugin[C: BaseModel](ABC):
    """Base for every Ostro plugin.

    ``Kernel.load`` makes the instance and hands it back, and the kernel keeps its lifecycle on
    it. The kernel calls ``apply`` once every service in ``requires`` is provided, and again
    each time the plugin restarts. It disposes the plugin's context, undoing everything the
    plugin registered, when one of those services goes away, when the plugin reloads, and when
    it unloads. A plugin does not override ``__init__``: per-activation state is set in
    ``apply``.

    Attributes:
        requires: Service classes the plugin reads through ``ctx.get``. Asking for a kernel
            service missing from this tuple is refused, so the kernel always knows what a
            plugin depends on.
        config: The validated configuration.
        state: Where the plugin is in its lifecycle.
        error: Why the last activation failed, while ``state`` is ``FAILED``.
        context: The plugin's context while it is active.
    """

    requires: ClassVar[tuple[type, ...]] = ()

    def __init__(self, config: C) -> None:
        self.config = config
        self.state = PluginState.PENDING
        self.error: Exception | None = None
        self.context: Context | None = None

    @abstractmethod
    async def apply(self, ctx: Context, config: C) -> None:
        """Register this plugin's services, handlers and cleanups.

        Services are provided here, before ``apply`` returns: the kernel starts the plugins
        waiting for them once it does. A raised exception undoes whatever was registered.

        Args:
            ctx: The plugin's own context.
            config: The validated configuration.
        """

    @classmethod
    def config_model(cls) -> type[BaseModel]:
        """Return the model the plugin's configuration validates against.

        It is the type argument given to ``BasePlugin``. A plugin that gives none takes
        ``NoConfig``.
        """
        for klass in cls.__mro__:
            for base in types.get_original_bases(klass):
                arguments = get_args(base) if get_origin(base) is BasePlugin else ()
                if arguments and isinstance(arguments[0], type):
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
