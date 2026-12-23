"""Kernel — brings the running plugins in line with the loaded ones, and reloads them live.

Every change goes to one supervisor task as a job, and only the supervisor starts or stops
plugins, so changes never interleave and nothing needs a lock. After each change the supervisor
converges: it stops the plugins whose requirements are gone, starts every plugin whose
requirements are met (those ready together start together), and publishes a new generation
when the set of running plugins changed.

A run holds the generation it opened with. A plugin that stops is retired rather than
disposed, and its cleanup runs once no open run holds a generation it is part of, so a reload
never pulls a service out from under a run. With no runs open, the old plugin is disposed
before its replacement starts.
"""

from __future__ import annotations

import asyncio
import importlib
import sys
from collections.abc import Awaitable, Callable
from contextlib import suppress
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
from operator import attrgetter
from typing import TYPE_CHECKING, Any, Self

from ostro.core.kernel.context import Context
from ostro.core.kernel.plugin import BasePlugin, PluginState
from ostro.lib.exceptions import (
    DependencyCycleError,
    PluginLoadError,
    PluginReloadError,
    ServiceConflictError,
    ServiceUnavailableError,
)

if TYPE_CHECKING:
    from types import TracebackType


@dataclass(slots=True, eq=False)
class Generation:
    """A published set of running plugins that runs read services and handlers from.

    The kernel publishes a new one each time the set of running plugins changes. A run keeps
    the generation it opened with, so plugins that stop while it is open stay alive for it.

    Attributes:
        number: One more than the generation before it.
        contexts: The running plugins' contexts, in load order.
        runs: How many open runs hold it.
    """

    number: int
    contexts: tuple[Context, ...]
    runs: int = 0


class Kernel:
    """The root of an Ostro process.

    Use it as ``async with Kernel() as kernel:`` so every plugin unloads at the end.
    """

    def __init__(self) -> None:
        self._plugins: list[BasePlugin] = []
        self._root = Context(self)
        self._generation = Generation(number=0, contexts=())
        self._generations: list[Generation] = [self._generation]
        self._retired: list[Context] = []
        self._jobs: asyncio.Queue[tuple[object, Callable[[], Awaitable[Any]], asyncio.Future[Any]]]
        self._jobs = asyncio.Queue()
        self._supervisor: asyncio.Task[None] | None = None
        self._supervising = ContextVar(f"ostro_supervising_{id(self)}", default=False)

    @property
    def root(self) -> Context:
        """The host's own context. It may use any service, and what it registers is kernel-wide."""
        return self._root

    @property
    def plugins(self) -> tuple[BasePlugin, ...]:
        """The loaded plugins, in load order."""
        return tuple(self._plugins)

    async def load[P: BasePlugin](self, plugin: P) -> P:
        """Load ``plugin``, and start it once every service it requires is provided.

        A plugin still waiting for a service stays ``PENDING`` and starts on its own when the
        service arrives. The kernel keeps the plugin's lifecycle on it, so one plugin is loaded
        into one kernel.

        Args:
            plugin: The plugin, made with its settings, such as ``LoopGuard(max_repeats=5)``.

        Returns:
            ``plugin``, which carries its own state from here on.

        Raises:
            PluginLoadError: The plugin is already loaded, or ``apply`` raised, or did not
                provide what it declared. A plugin that failed to start is not kept.
            ServiceConflictError: A loaded plugin or the host already provides one of its
                services.
            DependencyCycleError: Its requirements lead back to it.
        """
        await self.submit(partial(self.admit, plugin))
        return plugin

    async def unload(self, plugin: BasePlugin) -> None:
        """Stop a plugin and drop it. Plugins that depend on it go back to ``PENDING``."""
        await self.submit(partial(self.discard, plugin))

    async def reload(self, plugin: BasePlugin, **changes: Any) -> None:
        """Re-import a plugin's module and swap the edited code in, without a restart.

        The plugin and its dependents stop, the instance takes the edited class in place, so
        the caller's reference stays the plugin, and they start again. Its settings are the
        fields set when it was made, as they are now, with ``changes`` over them, validated
        against the edited class, so an edited default takes effect. Reloads of one plugin
        requested together run once. Service classes must live in modules that are not
        reloaded: a reload makes new class objects, and services are found by class.

        Args:
            plugin: The loaded plugin.
            changes: Settings to change as it reloads, by field name.

        Raises:
            PluginReloadError: The plugin lives in ``__main__``, or the edit failed to import or
                to validate, and nothing stopped; or the edited plugin failed to start, and the
                previous version is running again.
        """
        name = type(plugin).__qualname__
        if type(plugin).__module__ == "__main__":
            raise PluginReloadError(
                f"{name} is defined in the script being run, which cannot be re-imported; "
                "move it into a module to reload it",
                context={"plugin": name},
            )
        try:
            importlib.invalidate_caches()
            module = importlib.reload(sys.modules[type(plugin).__module__])
            settings = {field: getattr(plugin, field) for field in plugin.model_fields_set}
            edited = attrgetter(name)(module).model_validate(settings | changes)
        except Exception as error:
            raise PluginReloadError(
                f"{name} failed to reload: {error}", context={"plugin": name},
            ) from error
        await self.submit(partial(self.swap, plugin, edited), key=("reload", plugin))

    async def settle(self) -> None:
        """Converge now: stop what lost a requirement, start what can start, publish."""
        await self.submit(self.converge, key="settle")

    async def close(self) -> None:
        """Unload every plugin, newest first, dispose the root context, and stop the supervisor.

        Plugins still held by an open run are disposed anyway.
        """
        for plugin in reversed(self.plugins):
            await self.unload(plugin)
        await self._root.dispose()
        await self.collect(force=True)
        if self._supervisor is not None:
            self._supervisor.cancel()
            with suppress(asyncio.CancelledError):
                await self._supervisor

    async def submit(self, job: Callable[[], Awaitable[Any]], *, key: object = None) -> Any:
        """Queue ``job`` for the supervisor and return what it returns.

        Jobs run one at a time, in order. Of the jobs queued together with the same ``key``,
        only the last runs, and every caller gets its outcome.

        Raises:
            RuntimeError: Called from this kernel's supervisor or a task it started, such as a
                plugin's ``apply``. The supervisor would wait on itself forever.
        """
        if self._supervising.get():
            raise RuntimeError("A plugin cannot load, unload or reload plugins from apply")
        future = asyncio.get_running_loop().create_future()
        self._jobs.put_nowait((key, job, future))
        if self._supervisor is None or self._supervisor.done():
            self._supervisor = asyncio.create_task(self.supervise())
        return await future

    async def supervise(self) -> None:
        """Run queued jobs one at a time until cancelled. Only this task starts or stops plugins."""
        self._supervising.set(True)
        while True:
            batch = [await self._jobs.get()]
            while not self._jobs.empty():
                batch.append(self._jobs.get_nowait())
            waiting: dict[object, list[asyncio.Future[Any]]] = {}
            for key, _, future in batch:
                waiting.setdefault(future if key is None else key, []).append(future)
            for key, job, future in batch:
                futures = waiting[future if key is None else key]
                if future is not futures[-1]:
                    continue
                try:
                    result = await job()
                except Exception as error:
                    for each in futures:
                        if not each.done():
                            each.set_exception(error)
                else:
                    for each in futures:
                        if not each.done():
                            each.set_result(result)

    async def admit(self, plugin: BasePlugin) -> None:
        """Add ``plugin`` to the loaded set and converge. Runs on the supervisor.

        Raises:
            ServiceConflictError: Something already provides one of its services.
            DependencyCycleError: Its requirements lead back to it.
            PluginLoadError: It is already loaded, or failed to start and is dropped again.
        """
        name = type(plugin).__qualname__
        if plugin in self._plugins:
            raise PluginLoadError(f"{name} is already loaded", context={"plugin": name})
        self.check(plugin)
        self._plugins.append(plugin)
        await self.converge()
        if plugin._state is not PluginState.FAILED:
            return
        self._plugins.remove(plugin)
        plugin._state = PluginState.UNLOADED
        raise PluginLoadError(
            f"{name} failed to apply: {plugin._error}", context={"plugin": name},
        ) from plugin._error

    async def discard(self, plugin: BasePlugin) -> None:
        """Stop ``plugin``, drop it from the loaded set and converge. Runs on the supervisor."""
        if plugin not in self._plugins:
            return
        await self.stop(plugin)
        self._plugins.remove(plugin)
        plugin._state = PluginState.UNLOADED
        await self.converge()

    async def swap(self, plugin: BasePlugin, edited: BasePlugin) -> None:
        """Swap ``edited``'s class and settings into ``plugin``, and converge. On the supervisor.

        Raises:
            PluginReloadError: The plugin is not loaded; or the edited plugin conflicts, loops
                or fails to start, and the previous version is running again.
        """
        name = type(plugin).__qualname__
        if plugin not in self._plugins:
            raise PluginReloadError(f"{name} is not loaded", context={"plugin": name})
        previous = plugin.model_copy()
        await self.stop(plugin)
        try:
            plugin.become(edited)
            self.check(plugin)
        except Exception as error:
            failure: Exception | None = error
        else:
            await self.converge()
            if plugin._state is not PluginState.FAILED:
                return
            failure = plugin._error
        plugin.become(previous)
        plugin._state = PluginState.PENDING
        await self.converge()
        raise PluginReloadError(
            f"{name} failed to start after reload: {failure}", context={"plugin": name},
        ) from failure

    def check(self, plugin: BasePlugin) -> None:
        """Refuse a plugin whose services are taken or whose requirements lead back to it.

        Raises:
            ServiceConflictError: The host or another loaded plugin provides one of its
                services.
            DependencyCycleError: Following what it requires through what loaded plugins
                provide comes back to it.
        """
        others = [other for other in self._plugins if other is not plugin]
        for service in plugin.provides:
            if service in self._root._services or any(service in o.provides for o in others):
                raise ServiceConflictError(
                    f"{service.__name__} already has a provider",
                    context={"service": service.__qualname__},
                )
        stack, seen = [plugin], {plugin}
        while stack:
            current = stack.pop()
            for other in [*others, plugin]:
                if not set(current.requires) & set(other.provides):
                    continue
                if other is plugin:
                    name = type(plugin).__qualname__
                    raise DependencyCycleError(
                        f"{name} requires, through other plugins, a service it provides itself",
                        context={"plugin": name},
                    )
                if other not in seen:
                    seen.add(other)
                    stack.append(other)

    async def converge(self) -> None:
        """Bring the running plugins in line with the loaded ones. Runs on the supervisor.

        It stops the plugins whose requirements are gone, then publishes and collects, so with
        no runs open the stopped ones are disposed before anything starts. Then it starts every
        pending plugin whose requirements are met, in waves of those ready together, and
        publishes again.
        """
        for plugin in reversed(self._plugins):
            if plugin._context is not None and self.missing(plugin):
                await self.stop(plugin)
        await self.publish()
        while ready := [
            plugin for plugin in self._plugins
            if plugin._state is PluginState.PENDING and not self.missing(plugin)
        ]:
            await asyncio.gather(*(self.start(plugin) for plugin in ready))
        await self.publish()

    async def start(self, plugin: BasePlugin) -> None:
        """Apply ``plugin`` in a new context.

        A raise, or a declared service it did not provide, undoes what it registered and leaves
        it ``FAILED`` with the exception in ``_error``.
        """
        context = Context(self, owner=plugin)
        plugin._context = context
        name = type(plugin).__qualname__
        try:
            await plugin.apply(context)
            absent = [s.__name__ for s in plugin.provides if s not in context._services]
            if absent:
                raise ServiceUnavailableError(
                    f"{name} did not provide {', '.join(absent)}",
                    context={"plugin": name, "services": absent},
                )
        except Exception as error:
            plugin._state, plugin._error, plugin._context = PluginState.FAILED, error, None
            await context.dispose()
            return
        plugin._state, plugin._error = PluginState.ACTIVE, None

    async def stop(self, plugin: BasePlugin) -> None:
        """Stop ``plugin`` and, before it, every running plugin that requires what it provides.

        Their contexts retire: ``collect`` disposes them once no open run holds them.
        """
        if plugin._context is None:
            return
        for other in self._plugins:
            if other._context is not None and set(other.requires) & set(plugin.provides):
                await self.stop(other)
        self._retired.append(plugin._context)
        plugin._context, plugin._state = None, PluginState.PENDING

    async def publish(self) -> None:
        """Publish a generation if the running plugins changed, then collect retired contexts."""
        contexts = self.contexts()
        if contexts != self._generation.contexts:
            self._generation = Generation(number=self._generation.number + 1, contexts=contexts)
            self._generations.append(self._generation)
        await self.collect()

    async def collect(self, *, force: bool = False) -> None:
        """Dispose retired contexts no open run holds, oldest retired first.

        Args:
            force: Dispose them even when a run still holds them.
        """
        self._generations = [
            generation for generation in self._generations
            if generation.runs > 0 or generation is self._generation
        ]
        held = {context for generation in self._generations for context in generation.contexts}
        for context in list(self._retired):
            if (force or context not in held) and context in self._retired:
                self._retired.remove(context)
                await context.dispose()

    def pin(self) -> Generation:
        """Hold the current generation for a run that is opening, and return it."""
        self._generation.runs += 1
        return self._generation

    async def unpin(self, generation: Generation) -> None:
        """Release a generation a run held, and dispose what only it kept alive."""
        generation.runs -= 1
        await self.collect()

    def contexts(self) -> tuple[Context, ...]:
        """Return the contexts of the plugins running or starting now, in load order."""
        return tuple(plugin._context for plugin in self._plugins if plugin._context is not None)

    def missing(self, plugin: BasePlugin) -> tuple[type, ...]:
        """Return the services ``plugin`` requires that no host or running plugin provides."""
        running = (other.provides for other in self._plugins if other._state is PluginState.ACTIVE)
        available = set(self._root._services).union(*running)
        return tuple(service for service in plugin.requires if service not in available)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.close()
