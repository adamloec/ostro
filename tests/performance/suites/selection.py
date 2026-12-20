"""Selection: one or two tool calls, picked from every tool the world has."""

from tests.performance.cases import Case, Contains
from tests.performance.world import World


def cases() -> list[Case]:
    """Return the suite's cases."""
    asked = [
        ("acme_price", "What is ACME's share price?", ("142.5",)),
        ("hooli_price", "What is Hooli's share price?", ("305",)),
        ("berlin_keyboards", "How many keyboards does the Berlin warehouse, WH-2, hold?", ("10",)),
        ("dana_manager", "Who is Dana Ruiz's manager? Give their employee id.", ("E-150",)),
        ("sam_team", "Which team is Sam Lee on?", ("Data",)),
        ("priya_email", "What is Priya Nair's email address?", ("priya.nair@acme.test",)),
        ("translate", "Translate 'good morning' into Spanish.", ("buenos d",)),
        ("marathon", "Convert 26.2 miles to kilometres.", ("42.16",)),
        ("tokyo_sunrise", "When is sunrise in Tokyo tomorrow?", ("06:44", "6:44")),
        ("cairo_air", "What is the air quality index in Cairo?", ("88",)),
        ("refunds", "What is the refund policy for electronics?", ("30 days",)),
        ("euro", "How many US dollars does one euro buy?", ("1.09",)),
        ("lima_hotel", "What's the average hotel rate in Lima?", ("120",)),
        ("calendar", "What is on my calendar on 2026-12-22?", ("Budget sync",)),
        ("expenses", "Which document covers the expense policy? Give its id.", ("DOC-2",)),
    ]
    tools = tuple(World.catalog())
    return [
        Case("selection", name, prompt, (Contains(*said),), tools, instructions=Case.working)
        for name, prompt, said in asked
    ]
