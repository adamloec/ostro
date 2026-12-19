import asyncio

import pytest
from pydantic import BaseModel, ValidationError

from ostro.kernel import BasePlugin, Context, Kernel, NoConfig, PluginState
from ostro.lib.exceptions import (
    ContextDisposedError,
    PluginLoadError,
    ServiceConflictError,
    ServiceUnavailableError,
    UndeclaredServiceError,
)
from tests.plugins import (
    Greeter,
    GreeterConfig,
    GreeterPlugin,
    Journal,
    Polite,
    Shouted,
    WelcomePlugin,
)


class BrokenPlugin(BasePlugin[NoConfig]):
    requires = (Journal,)

    async def apply(self, ctx: Context, config: NoConfig) -> None:
        ctx.provide(Greeter, Polite("Hi"))
        ctx.effect(ctx.get(Journal).entries.clear)
        raise RuntimeError("no network")


class SneakyPlugin(BasePlugin[NoConfig]):
    async def apply(self, ctx: Context, config: NoConfig) -> None:
        ctx.get(Journal)


class SlowPlugin(BasePlugin[NoConfig]):
    requires = (Journal,)

    async def apply(self, ctx: Context, config: NoConfig) -> None:
        journal = ctx.get(Journal)
        journal.record("slow started")
        await asyncio.sleep(0)
        journal.record("slow applied")


class StrictConfig(BaseModel):
    api_key: str


class StrictPlugin(BasePlugin[StrictConfig]):
    async def apply(self, ctx: Context, config: StrictConfig) -> None:
        pass


async def test_a_plugin_waits_for_the_service_it_requires(kernel, journal):
    welcome = await kernel.load(WelcomePlugin)
    assert welcome.state is PluginState.PENDING
    assert kernel.missing(welcome) == (Greeter,)

    greeter = await kernel.load(GreeterPlugin, GreeterConfig(greeting="Hi"))

    assert greeter.state is PluginState.ACTIVE
    assert welcome.state is PluginState.ACTIVE
    assert journal.entries == ["greeter applied", "welcome applied: Hi, Ada"]


async def test_unloading_a_plugin_reverses_every_effect_it_made(kernel, journal):
    greeter = await kernel.load(GreeterPlugin)

    await kernel.unload(greeter)
    await kernel.root.emit(Shouted(word="hey"))

    assert greeter.state is PluginState.UNLOADED
    with pytest.raises(ServiceUnavailableError):
        kernel.root.get(Greeter)
    assert journal.entries == ["greeter applied", "greeter disposed"]


async def test_dependents_stop_before_their_provider_cleans_up(kernel, journal):
    greeter = await kernel.load(GreeterPlugin)
    welcome = await kernel.load(WelcomePlugin)

    await kernel.unload(greeter)

    assert welcome.state is PluginState.PENDING
    assert journal.entries[-2:] == ["welcome disposed", "greeter disposed"]


async def test_a_dependent_restarts_when_a_new_provider_arrives(kernel, journal):
    greeter = await kernel.load(GreeterPlugin)
    welcome = await kernel.load(WelcomePlugin)
    await kernel.unload(greeter)

    await kernel.load(GreeterPlugin, GreeterConfig(greeting="Howdy"))

    assert welcome.state is PluginState.ACTIVE
    assert journal.entries[-1] == "welcome applied: Howdy, Ada"


async def test_a_plugin_that_fails_to_apply_leaves_nothing_behind(kernel, journal):
    journal.record("before")

    with pytest.raises(PluginLoadError, match="no network") as raised:
        await kernel.load(BrokenPlugin)

    assert isinstance(raised.value.__cause__, RuntimeError)
    assert kernel.plugins == ()
    with pytest.raises(ServiceUnavailableError):
        kernel.root.get(Greeter)
    assert journal.entries == []


async def test_a_plugin_cannot_reach_a_service_it_did_not_declare(kernel, journal):
    with pytest.raises(PluginLoadError) as raised:
        await kernel.load(SneakyPlugin)

    assert isinstance(raised.value.__cause__, UndeclaredServiceError)


async def test_two_providers_of_one_service_conflict(kernel, journal):
    await kernel.load(GreeterPlugin)

    with pytest.raises(PluginLoadError) as raised:
        await kernel.load(GreeterPlugin)

    assert isinstance(raised.value.__cause__, ServiceConflictError)


async def test_a_missing_required_config_field_is_refused(kernel):
    with pytest.raises(ValidationError):
        await kernel.load(StrictPlugin)


async def test_asking_for_a_service_nothing_provides_is_refused(kernel):
    with pytest.raises(ServiceUnavailableError, match="Nothing provides Greeter"):
        kernel.root.get(Greeter)


async def test_a_disposed_context_refuses_new_registrations(kernel):
    run = kernel.root.scope()
    await run.dispose()

    with pytest.raises(ContextDisposedError):
        run.provide(Greeter, Polite("Hi"))


async def test_closing_the_kernel_unloads_every_plugin_dependents_first():
    journal = Journal()
    kernel = Kernel()
    kernel.root.provide(Journal, journal)
    greeter = await kernel.load(GreeterPlugin)
    welcome = await kernel.load(WelcomePlugin)

    await kernel.close()

    assert journal.entries[-2:] == ["welcome disposed", "greeter disposed"]
    assert greeter.state is PluginState.UNLOADED
    assert welcome.state is PluginState.UNLOADED


async def test_two_loads_at_once_never_interleave(kernel, journal):
    first, second = await asyncio.gather(kernel.load(SlowPlugin), kernel.load(SlowPlugin))

    assert first.state is PluginState.ACTIVE
    assert second.state is PluginState.ACTIVE
    assert journal.entries == ["slow started", "slow applied", "slow started", "slow applied"]


async def test_an_unload_waits_for_a_load_in_progress(kernel, journal):
    greeter = await kernel.load(GreeterPlugin)

    await asyncio.gather(kernel.load(SlowPlugin), kernel.unload(greeter))

    assert journal.entries[1:] == ["slow started", "slow applied", "greeter disposed"]
