"""Parallel: many independent calls a reply can make at once, then one answer over them all."""

from tests.performance.cases import Case, Contains
from tests.performance.world import World


def cases() -> list[Case]:
    """Return the suite's cases.

    Each case's checks are a list of accepted phrasings each: every one must be said.
    """
    warmest = "Which of these cities is warmest today: {}? Give its temperature."
    totals = "How many {} do we hold across all of our warehouses, in total?"
    every = "Paris, Oslo, Tokyo, Cairo, Lima, Denver, Mumbai, Reykjavik, Sydney, Nairobi"
    asked = [
        ("warmest_3", warmest.format("Paris, Oslo, Tokyo"), [("Tokyo",), ("22",)]),
        ("warmest_4", warmest.format("Lima, Denver, Reykjavik, Nairobi"), [("Nairobi",), ("21",)]),
        ("warmest_5", warmest.format("Paris, Oslo, Tokyo, Cairo, Lima"), [("Cairo",), ("31",)]),
        (
            "warmest_6",
            warmest.format("Mumbai, Sydney, Nairobi, Tokyo, Paris, Denver"),
            [("Mumbai",), ("29",)],
        ),
        ("warmest_10", warmest.format(every), [("Cairo",), ("31",)]),
        ("total_headphones", totals.format("headphones"), [("33",)]),
        ("total_mice", totals.format("mice"), [("92",)]),
        ("total_chargers", totals.format("chargers"), [("46",)]),
        (
            "dearest_share",
            "Whose share is worth most: Acme, Globex or Initech? Give its price.",
            [("ACME", "Acme"), ("142.5",)],
        ),
        (
            "cheapest_share",
            "Whose share is cheapest: Umbrella, Hooli or Globex? Give its price.",
            [("Globex", "GLBX"), ("88.2",)],
        ),
    ]
    tools = tuple(World.catalog())
    return [
        Case(
            "parallel",
            name,
            prompt,
            tuple(Contains(*said) for said in checks),
            tools,
            instructions=Case.working,
        )
        for name, prompt, checks in asked
    ]
