"""Speed of durable runs, against pydantic-ai and a Temporal workflow written by hand.

The model answers at once, so what differs is each framework's own work. The steps and the
history come out the same every time. The times are compared with each other, never with a fixed
number, so a slow machine fails nothing.
"""

from tests.performance.durable.profile import Profile


async def test_a_run_with_a_session_costs_less_than_pydantic_ais_with_none():
    costs = await Profile.measure(lookups=5, rounds=3, burst=3)
    ostro, rival = costs["ostro"], costs["pydantic-ai"]

    assert ostro.steps == costs["ostro, plugin"].steps == costs["by hand"].steps + 1
    assert ostro.history_kb < rival.history_kb / 3
    assert ostro.wall_ms < rival.wall_ms and ostro.cpu_ms < rival.cpu_ms
    assert ostro.replay_ms < rival.replay_ms and ostro.per_second > rival.per_second


async def test_a_sessions_history_grows_by_the_same_amount_with_every_call():
    sizes = [
        (await Profile.measure(lookups, rounds=1, burst=1, names=["ostro"]))["ostro"].history_kb
        for lookups in (2, 12, 22)
    ]

    assert sizes[2] - sizes[1] < (sizes[1] - sizes[0]) * 1.05
