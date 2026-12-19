"""Context — what a plugin or a run sees of the kernel, and everything it registered there.

Every registration made through a context (a service, a handler, a cleanup) is recorded as an
undo. Disposing the context disposes its child scopes, then runs its undos, newest first. A
plugin's context and the kernel's root register kernel-wide. A scope, a context opened with
``scope()``, keeps its services and handlers to itself and the scopes under it, so concurrent
runs never reach each other's.
"""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Sequence
from functools import partial
from typing import TYPE_CHECKING, Any, Self, cast, overload

from ostro.kernel.base import BasePlugin, Call, Query, Signal
from ostro.lib.exceptions import ContextDisposedError, ServiceConflictError, UndeclaredServiceError

if TYPE_CHECKING:
    from types import TracebackType

    from ostro.kernel.kernel import Kernel


class Context:
    """What a plugin or a run sees of the kernel.

    The kernel makes one for its host (``Kernel.root``) and one for each active plugin. A run
    opens a scope from either with ``scope()``: a scope is a context with a parent.
    """

    def __init__(
        self,
        kernel: Kernel,
        *,
        owner: BasePlugin[Any] | None = None,
        parent: Context | None = None,
    ) -> None:
        self._kernel = kernel
        self._owner = owner
        self._parent = parent
        self._undos: list[Callable[[], object]] = []
        self._children: list[Context] = []
        self._services: dict[type, object] = {}
        self._handlers: list[tuple[type, Callable[..., Any]]] = []
        self._disposed = False

    def scope_chain(self) -> list[Context]:
        """Return this scope and the scopes above it, nearest first.

        A plugin's context and the root are not scopes, so they return an empty list.
        """
        scopes: list[Context] = []
        context = self
        while context._parent is not None:
            scopes.append(context)
            context = context._parent
        return scopes

    def effect(self, undo: Callable[[], object]) -> Callable[[], Awaitable[None]]:
        """Record ``undo`` to run when this context is disposed.

        Args:
            undo: Called once, with no arguments; it may be a coroutine function.

        Returns:
            A function that runs ``undo`` now instead. Calling it again does nothing.

        Raises:
            ContextDisposedError: The context is already disposed.
        """
        if self._disposed:
            raise ContextDisposedError()
        self._undos.append(undo)
        return partial(self.release, undo)

    async def release(self, undo: Callable[[], object]) -> None:
        """Run a recorded ``undo`` now and stop tracking it. One already run does nothing."""
        if undo not in self._undos:
            return
        self._undos.remove(undo)
        result = undo()
        if inspect.isawaitable(result):
            await result

    def provide[T](self, service: type[T], implementation: T) -> Callable[[], Awaitable[None]]:
        """Make ``implementation`` the provider of ``service`` until it is undone.

        From a plugin's context or the root, the service is kernel-wide: plugins waiting for it
        start when the kernel next settles, which every load, unload and reload does. From a
        scope, only that scope and the scopes under it see it.

        Returns:
            A function that withdraws the service now.

        Raises:
            TypeError: ``implementation`` is not an instance of ``service``.
            ServiceConflictError: A provider already holds the service at that level.
            ContextDisposedError: The context is already disposed.
        """
        if not isinstance(implementation, service):
            raise TypeError(f"{type(implementation).__name__} is not a {service.__name__}")
        if self._disposed:
            raise ContextDisposedError()
        if self._parent is None:
            self._kernel.add_service(service, implementation, provider=self._owner)
            return self.effect(partial(self._kernel.remove_service, service))
        if service in self._services:
            raise ServiceConflictError(
                f"This scope already provides {service.__name__}",
                context={"service": service.__qualname__},
            )
        self._services[service] = implementation
        return self.effect(partial(self._services.pop, service, None))

    def get[T](self, service: type[T]) -> T:
        """Return the provider of ``service``.

        A scope looks in its own services, then in the scopes above it, then at the kernel.

        Raises:
            UndeclaredServiceError: A plugin asked for a kernel service it neither requires
                nor provides.
            ServiceUnavailableError: Nothing provides the service.
        """
        for scope in self.scope_chain():
            if service in scope._services:
                return cast(T, scope._services[service])
        owner = self._owner
        if (
            owner is not None
            and service not in owner.requires
            and service not in self._kernel.provided_by(owner)
        ):
            plugin = type(owner).__qualname__
            raise UndeclaredServiceError(
                f"{plugin} asked for {service.__name__} without listing it in requires",
                context={"plugin": plugin, "service": service.__qualname__},
            )
        return cast(T, self._kernel.service(service))

    @overload
    def on[S: Signal](
        self, event: type[S], handler: Callable[[S], Awaitable[None]],
    ) -> Callable[[], Awaitable[None]]: ...

    @overload
    def on[E: Call[Any]](
        self, event: type[E], handler: Callable[[E, Callable[[E], Awaitable[Any]]], Awaitable[Any]],
    ) -> Callable[[], Awaitable[None]]: ...

    @overload
    def on[Q: Query[Any]](
        self, event: type[Q], handler: Callable[[Q], Awaitable[Any]],
    ) -> Callable[[], Awaitable[None]]: ...

    def on(self, event: type, handler: Callable[..., Any]) -> Callable[[], Awaitable[None]]:
        """Handle ``event`` and its subclasses.

        What ``handler`` does depends on the kind of event: it hears a ``Signal``; it wraps a
        ``Call``, receiving the event and ``proceed``; it answers a ``Query``, or returns None
        to pass to the next responder.

        Returns:
            A function that removes the handler now.

        Raises:
            ContextDisposedError: The context is already disposed.
        """
        if self._disposed:
            raise ContextDisposedError()
        registry = self._kernel.root if self._parent is None else self
        entry = (event, handler)
        registry._handlers.append(entry)
        return self.effect(partial(registry._handlers.remove, entry))

    def handlers(self, event: object) -> list[Callable[..., Any]]:
        """Return the handlers ``event`` reaches from here, in the order they run.

        Kernel-wide handlers come first, then each scope's, from the outermost scope down to
        this one, each in the order they registered.
        """
        registries = [self._kernel.root, *reversed(self.scope_chain())]
        return [
            handler
            for registry in registries
            for kind, handler in registry._handlers
            if isinstance(event, kind)
        ]

    async def emit(self, signal: Signal) -> None:
        """Deliver ``signal`` to every listener it reaches.

        Every listener runs, even after one fails.

        Raises:
            ExceptionGroup: One or more listeners raised. It holds each of their errors.
        """
        errors: list[Exception] = []
        for listener in self.handlers(signal):
            try:
                await listener(signal)
            except Exception as error:
                errors.append(error)
        if errors:
            raise ExceptionGroup(f"Listeners failed on {type(signal).__name__}", errors)

    async def call[E: Call[Any], R](self, event: E, core: Callable[[E], Awaitable[R]]) -> R:
        """Run ``core`` on ``event`` inside every wrapper the event reaches, the first outermost.

        Returns:
            What the outermost wrapper returns, or ``core``'s result when there is none.
        """
        return await Context.proceed(event, self.handlers(event), core)

    @staticmethod
    async def proceed[E, R](
        event: E,
        wrappers: Sequence[Callable[..., Awaitable[Any]]],
        core: Callable[[E], Awaitable[R]],
    ) -> R:
        """Run ``event`` through ``wrappers``, outermost first, and then through ``core``."""
        if not wrappers:
            return await core(event)
        remaining = partial(Context.proceed, wrappers=wrappers[1:], core=core)
        return cast(R, await wrappers[0](event, remaining))

    async def ask[R](self, query: Query[R]) -> R | None:
        """Return the first answer to ``query`` that is not None, or None when no one answers."""
        for responder in self.handlers(query):
            answer = await responder(query)
            if answer is not None:
                return cast(R, answer)
        return None

    def scope(self) -> Context:
        """Open a child scope, disposed on its own or with this context.

        Use it as ``async with ctx.scope() as run:`` to dispose it when the block ends.

        Raises:
            ContextDisposedError: The context is already disposed.
        """
        if self._disposed:
            raise ContextDisposedError()
        child = Context(self._kernel, owner=self._owner, parent=self)
        self._children.append(child)
        return child

    async def dispose(self) -> None:
        """Dispose the child scopes, then run every recorded undo, newest first.

        Everything is undone even when one undo fails. A second call does nothing.

        Raises:
            ExceptionGroup: One or more undos raised. It holds each of their errors.
        """
        if self._disposed:
            return
        self._disposed = True
        errors: list[Exception] = []
        for child in reversed(list(self._children)):
            try:
                await child.dispose()
            except Exception as error:
                errors.append(error)
        for undo in reversed(list(self._undos)):
            try:
                await self.release(undo)
            except Exception as error:
                errors.append(error)
        if self._parent is not None and self in self._parent._children:
            self._parent._children.remove(self)
        if errors:
            raise ExceptionGroup("Disposing a context failed", errors)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.dispose()
