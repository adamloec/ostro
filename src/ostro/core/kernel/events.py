"""Event bases: a signal every listener hears, a call wrappers surround, a query answered once."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from functools import partial
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ostro.core.kernel.context import Context


class Signal:
    """Base for an event that every listener hears, in the order they registered."""


class Call[R]:
    """Base for an event that a core handles and wrappers surround.

    ``R`` is what the core returns. A wrapper receives the event and ``proceed``. It may pass a
    changed event to ``proceed``, answer without calling it, or change what comes back. The
    first wrapper registered is the outermost.
    """


class Listing[T](Call[list[T]]):
    """Base for a call that gathers a list: each wrapper adds its items to it.

    A plugin offers items by wrapping the call: ``ctx.on(ListTools, ListTools.offering(t))``. A
    scope can offer items to its own runs alone. Items list in the order their wrappers run:
    kernel-wide first, then a scope's own.
    """

    @classmethod
    def offering(
        cls, *items: T,
    ) -> Callable[[Any, Callable[[Any], Awaitable[list[T]]]], Awaitable[list[T]]]:
        """Return a wrapper that adds ``items`` to the list."""
        return partial(Listing.offer, items)

    @staticmethod
    async def offer[I](
        items: tuple[I, ...], event: Any, proceed: Callable[[Any], Awaitable[list[I]]],
    ) -> list[I]:
        """List ``items`` ahead of what the rest of the chain lists."""
        return [*items, *await proceed(event)]

    @staticmethod
    async def nothing(event: Any) -> list[Any]:
        """The core of the call: nothing until a wrapper offers something."""
        return []

    @classmethod
    async def listed(cls, ctx: Context, *items: T) -> list[T]:
        """Return what the call lists in the kernel scope ``ctx``, with ``items`` offered last.

        ``items`` are the scope's own, so what plugins offer lists ahead of them.
        """
        ctx.on(cls, cls.offering(*items))
        return await ctx.call(cls(), cls.nothing)


class Query[R]:
    """Base for an event answered by the first responder that returns something other than None.

    ``R`` is the type of the answer. Responders are asked in the order they registered.
    """
