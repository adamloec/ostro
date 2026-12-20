"""Plugins: a plugin's settings are its fields, and a plugin is equal only to itself."""

import pytest
from pydantic import ValidationError

from ostro.kernel import BasePlugin, Context, PluginState


class Keyed(BasePlugin):
    api_key: str

    async def apply(self, ctx: Context) -> None:
        pass


def test_a_plugins_settings_are_checked_when_it_is_made():
    with pytest.raises(ValidationError):
        Keyed()  # type: ignore[call-arg]

    assert Keyed(api_key="k").api_key == "k"


def test_two_plugins_made_alike_are_two_plugins():
    first, second = Keyed(api_key="k"), Keyed(api_key="k")

    assert first != second
    assert hash(first) != hash(second)
    assert first.state is PluginState.PENDING
