"""Context — what a plugin or a run sees of the kernel, and everything it registered there.

Every registration made through a context (a service, a handler, a cleanup) stays on that
context and is recorded as an undo. Disposing the context disposes its child scopes, then runs
its undos, newest first. A scope, a context opened with ``scope()``, keeps its services and
handlers to itself and the scopes under it, so concurrent runs never reach each other's. The
outermost scope of a run holds the kernel's current generation, so the plugins it started with
stay in place until it ends.
"""

import inspect
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from functools import partial
from typing import TYPE_CHECKING, Any, Self, cast, overload

from ostro.kernel.events import Call, Query, Signal
from ostro.kernel.plugin import BasePlugin
from ostro.lib.exceptions import (
    ContextDisposedError,
    ServiceConflictError,
    ServiceUnavailableError,
    UndeclaredServiceError,
)

if TYPE_CHECKING:
    from types import TracebackType

    from ostro.kernel.kernel import Generation, Kernel


class Context:
    """What a plugin or a run sees of the kernel.

    The kernel makes one for its host (``Kernel.root``) and one for each running plugin. A run
    opens a scope from either with ``scope()``: a scope is a context with a parent.
    """

    def __init__(
        self,
        kernel: Kernel,
        *,
        owner: BasePlugin | None = None,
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
        self._generation: Generation | None = None
        if parent is not None:
            self._generation = parent._generation or kernel.pin()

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

    def reach(self) -> list[Context]:
        """Return the root and the plugin contexts this context reads services and handlers from.

        A scope reads the generation its run holds. Anything else reads the plugins running now.
        """
        plugins = self._kernel.contexts() if self._generation is None else self._generation.contexts
        return [self._kernel.root, *plugins]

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

        A plugin provides the services it declares in ``provides``, and the host provides
        services through the root; both are kernel-wide. A scope's services are seen only by it
        and the scopes under it.

        Returns:
            A function that withdraws the service now. Withdrawing one the host provided stops
            the plugins that require it.

        Raises:
            TypeError: ``implementation`` is not an instance of ``service``.
            UndeclaredServiceError: A plugin provided a service missing from its ``provides``.
            ServiceConflictError: Something already provides the service at that level.
            ContextDisposedError: The context is already disposed.
        """
        if not isinstance(implementation, service):
            raise TypeError(f"{type(implementation).__name__} is not a {service.__name__}")
        if self._disposed:
            raise ContextDisposedError()
        owner = self._owner
        if owner is not None and service not in owner.provides:
            plugin = type(owner).__qualname__
            raise UndeclaredServiceError(
                f"{plugin} provided {service.__name__} without listing it in provides",
                context={"plugin": plugin, "service": service.__qualname__},
            )
        is_root = self is self._kernel.root
        taken = is_root and any(service in plugin.provides for plugin in self._kernel.plugins)
        if service in self._services or taken:
            raise ServiceConflictError(
                f"{service.__name__} already has a provider",
                context={"service": service.__qualname__},
            )
        self._services[service] = implementation
        return self.effect(partial(self.withdraw, service))

    async def withdraw(self, service: type) -> None:
        """Stop providing ``service``. From the root, the plugins that require it stop."""
        self._services.pop(service, None)
        if self is self._kernel.root:
            await self._kernel.settle()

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
        if owner is not None and service not in owner.requires and service not in owner.provides:
            plugin = type(owner).__qualname__
            raise UndeclaredServiceError(
                f"{plugin} asked for {service.__name__} without listing it in requires",
                context={"plugin": plugin, "service": service.__qualname__},
            )
        for context in self.reach():
            if service in context._services:
                return cast(T, context._services[service])
        raise ServiceUnavailableError(
            f"Nothing provides {service.__name__}", context={"service": service.__qualname__},
        )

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
        entry = (event, handler)
        self._handlers.append(entry)
        return self.effect(partial(self._handlers.remove, entry))

    def handlers(self, event: object) -> list[Callable[..., Any]]:
        """Return the handlers ``event`` reaches from here, in the order they run.

        The host's come first, then the plugins' in load order, then each scope's from the
        outermost down to this one; within each, the order they registered.
        """
        registries = [*self.reach(), *reversed(self.scope_chain())]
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

    def scope(self, owner: BasePlugin | None = None) -> Context:
        """Open a child scope, disposed on its own or with this context.

        The outermost scope of a run holds the kernel's current generation until it is
        disposed. Use it as ``async with ctx.scope() as run:`` so it ends with the block.

        Args:
            owner: The plugin applied in the scope, held to what it declares as a kernel
                plugin is. None for a run's own scope.

        Raises:
            ContextDisposedError: The context is already disposed.
        """
        if self._disposed:
            raise ContextDisposedError()
        child = Context(self._kernel, owner=owner, parent=self)
        self._children.append(child)
        return child

    @asynccontextmanager
    async def applying(self, plugins: Sequence[BasePlugin]) -> AsyncGenerator[Context]:
        """Open a scope with a copy of each plugin applied, and a run's scope inside them all.

        Each plugin gets a scope of its own inside the last one's, so their handlers wrap in
        list order, a later plugin finds what an earlier one provides, and runs never share a
        plugin's state. Everything closes, innermost first, when the block ends.

        Yields:
            The run's scope, innermost.

        Raises:
            ServiceUnavailableError: A plugin did not provide a service it lists in provides.
            UndeclaredServiceError: A plugin provided or asked for a service it does not list.
        """
        async with AsyncExitStack() as stack:
            outer = self
            for plugin in plugins:
                copy = plugin.model_copy()
                outer = await stack.enter_async_context(outer.scope(copy))
                await copy.activate(outer)
            yield await stack.enter_async_context(outer.scope())

    async def dispose(self) -> None:
        """Dispose the child scopes, run every recorded undo, newest first, and end the run.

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
        parent = self._parent
        if parent is not None and self in parent._children:
            parent._children.remove(self)
        if parent is not None and parent._parent is None and self._generation is not None:
            await self._kernel.unpin(self._generation)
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
