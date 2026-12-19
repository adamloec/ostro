"""Hot reload: each test writes a plugin module to disk, loads it, edits the file and reloads.

The module is named ``editable_plugin``. The fixture drops it from ``sys.modules`` afterwards and
turns bytecode caching off, so an edit made within the same second is never served stale. The
plugin records ``<greeting> disposed`` in the journal when its context is disposed.
"""

import asyncio
import importlib
import sys

import pytest

from ostro.kernel import PluginState
from ostro.lib.exceptions import PluginReloadError
from tests.plugins import Greeter, WelcomePlugin

PLUGIN_SOURCE = '''
from functools import partial

from pydantic import BaseModel

from ostro.kernel import BasePlugin, Context
from tests.plugins import Greeter, Journal, Polite


class EditableConfig(BaseModel):
    greeting: str = "GREETING"


class EditablePlugin(BasePlugin[EditableConfig]):
    requires = (Journal,)
    provides = (Greeter,)

    async def apply(self, ctx: Context, config: EditableConfig) -> None:
        BODY
'''

PROVIDE = (
    "ctx.provide(Greeter, Polite(config.greeting))\n"
    "        ctx.effect(partial(ctx.get(Journal).record, f'{config.greeting} disposed'))"
)

BREAK = "raise RuntimeError('bad edit')"


@pytest.fixture
def edit(tmp_path, monkeypatch):
    """Return a function that writes ``editable_plugin.py`` with a greeting and an apply body."""
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    path = tmp_path / "editable_plugin.py"

    def write(greeting: str = "Hello", body: str = PROVIDE):
        path.write_text(PLUGIN_SOURCE.replace("GREETING", greeting).replace("BODY", body))
        importlib.invalidate_caches()
        return importlib.import_module("editable_plugin")

    yield write
    sys.modules.pop("editable_plugin", None)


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

    edit("Hello", body=BREAK)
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

    edit("Hello", body="def (")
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
