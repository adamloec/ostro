"""Kernel — loads plugins in dependency order, holds kernel-wide services, reloads plugins live.

A plugin waits in ``PENDING`` until every service it requires is provided, starts when the last
one arrives, and goes back to waiting when one is withdrawn. Plugins that depend on a provider
stop before the provider does, so a provider's cleanup never runs under a plugin still using it.
"""

from __future__ import annotations

import asyncio
import importlib
import sys
from collections.abc import AsyncGenerator, Collection
from contextlib import asynccontextmanager
from operator import attrgetter
from typing import TYPE_CHECKING, Any, Self

from pydantic import BaseModel

from ostro.kernel.base import BasePlugin
from ostro.kernel.context import Context
from ostro.kernel.models import PluginState
from ostro.lib.exceptions import (
    PluginLoadError,
    PluginReloadError,
    ServiceConflictError,
    ServiceUnavailableError,
)

if TYPE_CHECKING:
    from types import TracebackType


class Kernel:
    """The root of an Ostro process.

    Use it as ``async with Kernel() as kernel:`` so every plugin unloads at the end. Loads,
    unloads, reloads and settles run one at a time, so concurrent callers never interleave.
    """

    def __init__(self) -> None:
        self._plugins: list[BasePlugin[Any]] = []
        self._services: dict[type, object] = {}
        self._providers: dict[type, BasePlugin[Any] | None] = {}
        self._root = Context(self)
        self._lock = asyncio.Lock()
        self._holder: asyncio.Task[Any] | None = None

    @property
    def root(self) -> Context:
        """The host's own context. It may use any service, and what it registers is kernel-wide."""
        return self._root

    @property
    def plugins(self) -> tuple[BasePlugin[Any], ...]:
        """The loaded plugins, in load order."""
        return tuple(self._plugins)

    @asynccontextmanager
    async def exclusive(self) -> AsyncGenerator[None]:
        """Hold the kernel's lock, so loads, unloads, reloads and settles run one at a time.

        The task holding it may enter again, which is how a load settles and a reload stops its
        dependents. A plugin's ``apply`` runs under the lock, so it must not wait on another
        task that loads, unloads or reloads a plugin: that task would wait for ``apply``.
        """
        task = asyncio.current_task()
        if task is not None and task is self._holder:
            yield
            return
        async with self._lock:
            self._holder = task
            try:
                yield
            finally:
                self._holder = None

    async def load[P: BasePlugin[Any]](self, plugin: type[P], config: BaseModel | None = None) -> P:
        """Load a plugin, and start it once every service it requires is provided.

        A plugin still waiting for a service comes back ``PENDING`` and starts on its own when
        the service arrives.

        Args:
            plugin: The plugin class.
            config: Its configuration. None validates an empty one, so a required field fails.

        Returns:
            The plugin instance, which carries its own state from here on.

        Raises:
            pydantic.ValidationError: The configuration does not validate.
            PluginLoadError: ``apply`` raised. The plugin is not kept.
        """
        async with self.exclusive():
            settings = plugin.config_model().model_validate(config if config is not None else {})
            instance = plugin(settings)
            self._plugins.append(instance)
            await self.settle()
            if instance.state is not PluginState.FAILED:
                return instance
            self._plugins.remove(instance)
            instance.state = PluginState.UNLOADED
            raise PluginLoadError(
                f"{plugin.__qualname__} failed to apply: {instance.error}",
                context={"plugin": plugin.__qualname__},
            ) from instance.error

    async def unload(self, plugin: BasePlugin[Any]) -> None:
        """Stop a plugin and drop it. Plugins that depend on it go back to ``PENDING``."""
        async with self.exclusive():
            if plugin not in self._plugins:
                return
            await self.deactivate(plugin)
            self._plugins.remove(plugin)
            plugin.state = PluginState.UNLOADED

    async def reload(self, plugin: BasePlugin[Any], config: BaseModel | None = None) -> None:
        """Re-import a plugin's module and swap the edited code in, without a restart.

        The plugin stops, undoing everything it registered, takes the edited class in place, so
        the instance the caller holds stays the plugin, and starts again. Its configuration is
        ``config``, or the fields set in the current one validated against the edited model, so
        an edited default takes effect. Dependents restart around it. Service classes must live
        in modules that are not reloaded: a reload makes new class objects, and services are
        found by class.

        Raises:
            PluginReloadError: The plugin is not loaded or lives in ``__main__``; the edit
                failed to import or to validate, and the plugin never stopped; or the edited
                plugin failed to start, and the previous version is running again.
        """
        async with self.exclusive():
            previous, previous_config = type(plugin), plugin.config
            name = previous.__qualname__
            if plugin not in self._plugins:
                raise PluginReloadError(f"{name} is not loaded", context={"plugin": name})
            if previous.__module__ == "__main__":
                raise PluginReloadError(
                    f"{name} is defined in the script being run, which cannot be re-imported; "
                    "move it into a module to reload it",
                    context={"plugin": name},
                )
            try:
                importlib.invalidate_caches()
                module = importlib.reload(sys.modules[previous.__module__])
                edited = attrgetter(name)(module)
                source = config if config is not None else previous_config
                fields = source.model_dump(exclude_unset=True)
                settings = edited.config_model().model_validate(fields)
            except Exception as error:
                raise PluginReloadError(
                    f"{name} failed to reload: {error}", context={"plugin": name},
                ) from error
            await self.deactivate(plugin)
            try:
                plugin.__class__ = edited
            except TypeError as error:
                failure: Exception | None = error
            else:
                plugin.config = settings
                await self.settle()
                if plugin.state is not PluginState.FAILED:
                    return
                failure = plugin.error
            plugin.__class__, plugin.config = previous, previous_config
            plugin.state = PluginState.PENDING
            await self.settle()
            raise PluginReloadError(
                f"{name} failed to start after reload: {failure}", context={"plugin": name},
            ) from failure

    async def settle(self) -> None:
        """Start every pending plugin whose required services are all provided, until none can.

        Each start runs the plugin's ``apply`` in a new context. A failing ``apply`` has what it
        registered undone, and leaves the plugin ``FAILED`` with the exception in ``error``.
        """
        async with self.exclusive():
            started = True
            while started:
                started = False
                for plugin in list(self._plugins):
                    if plugin.state is not PluginState.PENDING or self.missing(plugin):
                        continue
                    started = True
                    context = Context(self, owner=plugin)
                    plugin.context = context
                    try:
                        await plugin.apply(context, plugin.config)
                    except Exception as error:
                        plugin.state, plugin.error, plugin.context = PluginState.FAILED, error, None
                        await context.dispose()
                        continue
                    plugin.state, plugin.error = PluginState.ACTIVE, None

    async def deactivate(self, plugin: BasePlugin[Any]) -> None:
        """Stop the plugins that depend on ``plugin``, then undo everything it registered.

        The plugin returns to ``PENDING``.
        """
        async with self.exclusive():
            await self.stop_dependents(self.provided_by(plugin))
            context = plugin.context
            plugin.context = None
            plugin.state = PluginState.PENDING
            if context is not None:
                await context.dispose()

    async def close(self) -> None:
        """Unload every plugin, newest first, then dispose the root context."""
        async with self.exclusive():
            for plugin in reversed(list(self._plugins)):
                await self.unload(plugin)
            await self._root.dispose()

    def missing(self, plugin: BasePlugin[Any]) -> tuple[type, ...]:
        """Return the services ``plugin`` requires that nothing provides yet."""
        return tuple(service for service in plugin.requires if service not in self._services)

    def provided_by(self, plugin: BasePlugin[Any]) -> set[type]:
        """Return the kernel-wide services ``plugin`` provides."""
        return {service for service, provider in self._providers.items() if provider is plugin}

    def service(self, service: type) -> object:
        """Return the kernel-wide provider of ``service``.

        Raises:
            ServiceUnavailableError: Nothing provides it.
        """
        if service not in self._services:
            raise ServiceUnavailableError(
                f"Nothing provides {service.__name__}", context={"service": service.__qualname__},
            )
        return self._services[service]

    def add_service(
        self, service: type, implementation: object, *, provider: BasePlugin[Any] | None,
    ) -> None:
        """Register a kernel-wide service. ``Context.provide`` calls this.

        Raises:
            ServiceConflictError: Something already provides it.
        """
        if service in self._services:
            raise ServiceConflictError(
                f"{service.__name__} already has a provider",
                context={"service": service.__qualname__},
            )
        self._services[service] = implementation
        self._providers[service] = provider

    async def remove_service(self, service: type) -> None:
        """Withdraw a kernel-wide service, after stopping the plugins that require it."""
        async with self.exclusive():
            await self.stop_dependents({service})
            self._services.pop(service, None)
            self._providers.pop(service, None)

    async def stop_dependents(self, services: Collection[type]) -> None:
        """Return every active plugin that requires one of ``services`` to ``PENDING``."""
        for plugin in list(self._plugins):
            if plugin.state is PluginState.ACTIVE and set(plugin.requires) & set(services):
                await self.deactivate(plugin)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.close()
