"""Kernel tests: loading, unloading, dependency order, the supervisor and hot reload.

The reload tests write a plugin module named ``editable_plugin`` to disk, load it, edit the file
and reload. The ``edit`` fixture drops the module from ``sys.modules`` afterwards and turns
bytecode caching off, so an edit made within the same second is never served stale. The plugin
records ``<greeting> disposed`` in the journal when its context is disposed.
"""

import asyncio
import importlib
import sys

import pytest
from pydantic import BaseModel, ValidationError

from ostro.kernel import BasePlugin, Context, Kernel, NoConfig, PluginState
from ostro.lib.exceptions import (
    DependencyCycleError,
    PluginLoadError,
    PluginReloadError,
    ServiceConflictError,
    ServiceUnavailableError,
    UndeclaredServiceError,
)
from tests.kernel.plugins import (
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
    provides = (Greeter,)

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


class Gate:
    """A service the host provides late, so plugins wait for it."""


class GatedPlugin(SlowPlugin):
    requires = (Journal, Gate)


class Left:
    """One side of a dependency cycle."""


class Right:
    """The other side of a dependency cycle."""


class LeftPlugin(BasePlugin[NoConfig]):
    requires = (Right,)
    provides = (Left,)

    async def apply(self, ctx: Context, config: NoConfig) -> None:
        ctx.provide(Left, Left())


class RightPlugin(BasePlugin[NoConfig]):
    requires = (Left,)
    provides = (Right,)

    async def apply(self, ctx: Context, config: NoConfig) -> None:
        ctx.provide(Right, Right())


class PromisingPlugin(BasePlugin[NoConfig]):
    provides = (Greeter,)

    async def apply(self, ctx: Context, config: NoConfig) -> None:
        pass


class OverreachingPlugin(BasePlugin[NoConfig]):
    async def apply(self, ctx: Context, config: NoConfig) -> None:
        ctx.provide(Greeter, Polite("Hi"))


class MeddlingPlugin(BasePlugin[NoConfig]):
    requires = (Kernel,)

    async def apply(self, ctx: Context, config: NoConfig) -> None:
        await ctx.get(Kernel).load(GreeterPlugin)


class StrictConfig(BaseModel):
    api_key: str


class StrictPlugin(BasePlugin[StrictConfig]):
    async def apply(self, ctx: Context, config: StrictConfig) -> None:
        pass


@pytest.fixture
def edit(tmp_path, monkeypatch):
    """Return a function that writes ``editable_plugin.py`` and imports it.

    The plugin provides a ``Greeter`` with ``greeting`` and records ``<greeting> disposed`` when
    its context is disposed. ``apply`` replaces the body of its ``apply`` method.
    """
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    path = tmp_path / "editable_plugin.py"

    def write(greeting: str = "Hello", apply: str | None = None):
        body = apply or (
            "ctx.provide(Greeter, Polite(config.greeting))\n"
            "        ctx.effect(partial(ctx.get(Journal).record, f'{config.greeting} disposed'))"
        )
        path.write_text(f'''from functools import partial

from pydantic import BaseModel

from ostro.kernel import BasePlugin, Context
from tests.kernel.plugins import Greeter, Journal, Polite


class EditableConfig(BaseModel):
    greeting: str = "{greeting}"


class EditablePlugin(BasePlugin[EditableConfig]):
    requires = (Journal,)
    provides = (Greeter,)

    async def apply(self, ctx: Context, config: EditableConfig) -> None:
        {body}
''')
        importlib.invalidate_caches()
        return importlib.import_module("editable_plugin")

    yield write
    sys.modules.pop("editable_plugin", None)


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

    with pytest.raises(ServiceConflictError, match="Greeter already has a provider"):
        await kernel.load(GreeterPlugin)

    assert journal.entries == ["greeter applied"]


async def test_a_missing_required_config_field_is_refused(kernel):
    with pytest.raises(ValidationError):
        await kernel.load(StrictPlugin)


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


async def test_plugins_waiting_on_the_same_service_start_together(kernel, journal):
    first = await kernel.load(GatedPlugin)
    second = await kernel.load(GatedPlugin)

    kernel.root.provide(Gate, Gate())
    await kernel.settle()

    assert first.state is second.state is PluginState.ACTIVE
    assert journal.entries == ["slow started", "slow started", "slow applied", "slow applied"]


async def test_withdrawing_a_host_service_stops_the_plugins_that_require_it(kernel, journal):
    withdraw = kernel.root.provide(Gate, Gate())
    gated = await kernel.load(GatedPlugin)

    await withdraw()

    assert gated.state is PluginState.PENDING
    assert kernel.missing(gated) == (Gate,)


async def test_a_dependency_cycle_is_refused_at_load(kernel):
    await kernel.load(LeftPlugin)

    with pytest.raises(DependencyCycleError, match="RightPlugin"):
        await kernel.load(RightPlugin)

    assert [type(plugin) for plugin in kernel.plugins] == [LeftPlugin]


async def test_a_plugin_must_provide_what_it_declares(kernel):
    with pytest.raises(PluginLoadError, match="did not provide Greeter") as raised:
        await kernel.load(PromisingPlugin)

    assert isinstance(raised.value.__cause__, ServiceUnavailableError)


async def test_a_plugin_cannot_provide_what_it_did_not_declare(kernel):
    with pytest.raises(PluginLoadError) as raised:
        await kernel.load(OverreachingPlugin)

    assert isinstance(raised.value.__cause__, UndeclaredServiceError)


async def test_a_plugin_that_changes_the_kernel_from_apply_fails_instead_of_hanging(kernel):
    kernel.root.provide(Kernel, kernel)

    with pytest.raises(PluginLoadError) as raised:
        await kernel.load(MeddlingPlugin)

    assert isinstance(raised.value.__cause__, RuntimeError)


async def test_editing_a_plugin_swaps_it_in_without_a_restart(kernel, journal, edit):
    module = edit("Hello")
    greeter = await kernel.load(module.EditablePlugin)
    welcome = await kernel.load(WelcomePlugin)

    edited = edit("Good day")
    await kernel.reload(greeter)

    assert type(greeter) is edited.EditablePlugin
    assert greeter.state is PluginState.ACTIVE
    assert kernel.root.get(Greeter).greet("Ada") == "Good day, Ada"
    assert welcome.state is PluginState.ACTIVE
    assert journal.entries == [
        "welcome applied: Hello, Ada",
        "welcome disposed",
        "Hello disposed",
        "welcome applied: Good day, Ada",
    ]


async def test_a_reload_can_take_new_config(kernel, journal, edit):
    module = edit("Hello")
    greeter = await kernel.load(module.EditablePlugin)

    await kernel.reload(greeter, module.EditableConfig(greeting="Hey"))

    assert kernel.root.get(Greeter).greet("Ada") == "Hey, Ada"


async def test_an_edit_that_fails_to_apply_brings_back_the_previous_version(kernel, journal, edit):
    module = edit("Hello")
    greeter = await kernel.load(module.EditablePlugin)

    edit("Hello", apply="raise RuntimeError('bad edit')")
    with pytest.raises(PluginReloadError, match="bad edit"):
        await kernel.reload(greeter)

    assert greeter.state is PluginState.ACTIVE
    assert kernel.root.get(Greeter).greet("Ada") == "Hello, Ada"


async def test_a_plugin_in_the_running_script_cannot_reload(kernel, journal, edit, monkeypatch):
    module = edit("Hello")
    greeter = await kernel.load(module.EditablePlugin)
    monkeypatch.setattr(module.EditablePlugin, "__module__", "__main__")

    with pytest.raises(PluginReloadError, match="move it into a module"):
        await kernel.reload(greeter)

    assert greeter.state is PluginState.ACTIVE


async def test_an_edit_that_does_not_import_leaves_the_plugin_running(kernel, journal, edit):
    module = edit("Hello")
    greeter = await kernel.load(module.EditablePlugin)
    welcome = await kernel.load(WelcomePlugin)

    edit("Hello", apply="def (")
    with pytest.raises(PluginReloadError, match="failed to reload"):
        await kernel.reload(greeter)

    assert greeter.state is PluginState.ACTIVE
    assert welcome.state is PluginState.ACTIVE
    assert journal.entries == ["welcome applied: Hello, Ada"]


async def test_a_run_keeps_the_version_it_opened_with_through_a_reload(kernel, journal, edit):
    module = edit("Hello")
    greeter = await kernel.load(module.EditablePlugin)

    async with kernel.root.scope() as run:
        edit("Good day")
        await kernel.reload(greeter)

        assert run.get(Greeter).greet("Ada") == "Hello, Ada"
        async with kernel.root.scope() as later:
            assert later.get(Greeter).greet("Ada") == "Good day, Ada"
        assert journal.entries == []

    assert journal.entries == ["Hello disposed"]


async def test_reloads_of_one_plugin_requested_together_run_once(kernel, journal, edit):
    module = edit("Hello")
    greeter = await kernel.load(module.EditablePlugin)

    edit("Good day")
    await asyncio.gather(kernel.reload(greeter), kernel.reload(greeter))

    assert journal.entries == ["Hello disposed"]
    assert kernel.root.get(Greeter).greet("Ada") == "Good day, Ada"
