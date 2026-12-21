"""Print what a durable run costs each way: ``uv run python -m tests.performance.durable``."""

import asyncio
from dataclasses import astuple

from tests.performance.durable.profile import Profile

for lookups in (2, 20, 45):
    costs = asyncio.run(Profile.measure(lookups, rounds=5, burst=5))
    print(f"\n{lookups} tool calls      wall ms  cpu ms  runs/s  steps  history KB  replay ms")
    for name, cost in costs.items():
        wall, cpu, rate, steps, history, replay = astuple(cost)
        print(f"{name:18}{wall:9.1f}{cpu:8.1f}{rate:8.1f}{steps:7}{history:12.1f}{replay:11.1f}")
