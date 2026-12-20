"""Chains: three to eight calls in a row, each needing what the one before found."""

from tests.performance.cases import Case, Contains
from tests.performance.world import World


def cases() -> list[Case]:
    """Return the suite's cases.

    Each case's checks are a list of accepted phrasings each: every one must be said.
    """
    arriving = "When will the latest order of the customer with the email {} arrive? Give the date."
    paid = "What did the customer with the email {} pay for their first order?"
    cheapest = "What is the cheapest flight from {} to {}, and its fare?"
    asked = [
        (
            "ana_arrival",
            arriving.format("ana@example.com"),
            [("2026-12-22", "December 22", "Dec 22")],
        ),
        (
            "ben_arrival",
            arriving.format("ben@example.com"),
            [("2026-12-19", "December 19", "Dec 19", "today")],
        ),
        (
            "cara_arrival",
            arriving.format("cara@example.com"),
            [("2026-12-30", "December 30", "Dec 30")],
        ),
        (
            "dev_arrival",
            arriving.format("dev@example.com"),
            [("pack", "no shipment", "not shipped", "not yet shipped", "hasn't shipped")],
        ),
        ("ana_first_total", paid.format("ana@example.com"), [("89",)]),
        ("cara_first_total", paid.format("cara@example.com"), [("240",)]),
        (
            "sam_manager_email",
            "What is the email address of Sam Lee's manager?",
            [("priya.nair@acme.test",)],
        ),
        (
            "omar_manager_team",
            "Which team is Omar Haddad's manager on? Name the manager too.",
            [("Design",), ("Kim Ito",)],
        ),
        (
            "dana_skip_level",
            "What is the email address of the manager of Dana Ruiz's manager?",
            [("ines.moreau@acme.test",)],
        ),
        ("paris_tokyo", cheapest.format("Paris", "Tokyo"), [("FL-302",), ("610",)]),
        ("oslo_sydney", cheapest.format("Oslo", "Sydney"), [("FL-402",), ("1185", "1,185")]),
        (
            "denver_fahrenheit",
            "What is today's temperature in Denver, in Fahrenheit?",
            [("48.2", "48°", "48 °", "48 F", "48 degrees")],
        ),
    ]
    tools = tuple(World.catalog())
    return [
        Case(
            "chains",
            name,
            prompt,
            tuple(Contains(*said) for said in checks),
            tools,
            instructions=Case.working,
        )
        for name, prompt, checks in asked
    ]
