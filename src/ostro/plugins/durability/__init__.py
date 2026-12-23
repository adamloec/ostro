"""Durability plugins: a run's model replies and tool calls as durable steps of an engine.

``BaseDurability`` is what every engine fills in. Each engine has its own module, which needs that
engine's extra: ``ostro[temporal]`` for ``ostro.plugins.durability.temporal``. ``GitProject`` keeps
the files a run changes, so another worker can go on with them.
"""

from ostro.core.durability import BaseDurability, Offer
from ostro.plugins.durability.git import GitProject

__all__ = ["BaseDurability", "GitProject", "Offer"]
