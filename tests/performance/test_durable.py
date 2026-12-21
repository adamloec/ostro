"""Speed of durable runs, against pydantic-ai and a Temporal workflow written by hand.

The model answers at once, so what differs is each framework's own work. The steps and the
history come out the same every time. The times are compared with each other, never with a fixed
number, so a slow machine fails nothing.
"""

from tests.performance.durable.profile import Profile


async def test_a_durable_run_costs_less_than_pydantic_ais_and_little_more_than_one_by_hand():
    costs = await Profile.measure(lookups=5, rounds=3, burst=5)
    floor, ostro, rival = costs["by hand"], costs["ostro"], costs["pydantic-ai"]

    assert ostro.steps == costs["ostro, plugin"].steps == floor.steps + 1
    assert ostro.history_kb < rival.history_kb
    assert ostro.cpu_ms - floor.cpu_ms < rival.cpu_ms - floor.cpu_ms
    assert ostro.wall_ms < rival.wall_ms and ostro.replay_ms < rival.replay_ms
    assert ostro.per_second > rival.per_second
