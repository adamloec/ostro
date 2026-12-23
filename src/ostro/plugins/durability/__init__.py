"""Durability plugins: a run's model replies and tool calls as durable steps of an engine.

``BaseDurability`` is what every engine fills in. Each engine has its own module, which needs that
engine's extra: ``ostro[temporal]`` for ``ostro.plugins.durability.temporal``.
"""

from ostro.core.durability import BaseDurability, Offer

__all__ = ["BaseDurability", "Offer"]
