"""Print what a durable run costs each way: ``uv run python -m tests.performance.durable``."""

import asyncio
from dataclasses import astuple

from tests.performance.durable.profile import Profile

for lookups in (1, 5, 20):
    costs = asyncio.run(Profile.measure(lookups, rounds=9, burst=10))
    print(f"\n{lookups} tool calls   wall ms  cpu ms  runs/s  steps  history KB  replay ms")
    for name, cost in costs.items():
        wall, cpu, rate, steps, history, replay = astuple(cost)
        print(f"{name:15}{wall:9.1f}{cpu:8.1f}{rate:8.0f}{steps:7}{history:12.1f}{replay:11.1f}")
