"""Benchmarks: Ostro and other agent frameworks on the same tasks, models, tools and prompts.

``world`` is the fixed data and tools every task uses; ``suites`` the tasks, each with checks
on its answer; ``frameworks`` one adapter per framework, so adding one is adding an adapter.
``live`` runs them against the real APIs side by side, ``report`` sums the runs up, and
``overhead`` replays kept replies to measure each framework's own cost. See ``__main__``.
"""
