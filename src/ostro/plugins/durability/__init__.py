"""Durability plugins: a run's model replies and tool calls as durable steps of an engine.

``base`` holds what every engine fills in. Each engine has its own module, which needs that
engine's extra: ``ostro[temporal]`` for ``ostro.plugins.durability.temporal``.
"""

from ostro.plugins.durability.base import BaseDurability, Offer

__all__ = ["BaseDurability", "Offer"]
