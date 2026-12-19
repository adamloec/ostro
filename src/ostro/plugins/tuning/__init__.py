"""Tuning plugins: how each request asks the model, chosen request by request."""

from ostro.plugins.tuning.effort import AdaptiveEffort, AdaptiveEffortConfig

__all__ = ["AdaptiveEffort", "AdaptiveEffortConfig"]
