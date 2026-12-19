"""Guard plugins: they notice a run going nowhere and turn it around."""

from ostro.plugins.guards.loops import LoopGuard, LoopGuardConfig

__all__ = ["LoopGuard", "LoopGuardConfig"]
