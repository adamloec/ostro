"""Streaming: long replies, hundreds to thousands of streamed pieces each."""

from tests.performance.cases import Case, Contains
from tests.performance.world import World


def cases() -> list[Case]:
    """Return the suite's cases.

    Each case's checks are a list of accepted phrasings each: every one must be said.
    """
    ended = "End it with the line THE END."
    counting = "Count from 1 to {}, one number per line, and nothing else."
    asked = [
        ("count_300", counting.format(300), [("299",), ("300",)]),
        ("count_600", counting.format(600), [("599",), ("600",)]),
        (
            "story",
            f"Write a story of about 600 words about a conductor on a night train. {ended}",
            [("THE END",)],
        ),
        (
            "essay",
            f"Write an essay of about 1,000 words on the history of the bicycle. {ended}",
            [("THE END",)],
        ),
        (
            "animals",
            "List 100 different animals, numbered from 1 to 100, one per line.",
            [("100",)],
        ),
        (
            "squares_table",
            "Write a Markdown table of the numbers 1 to 50 and their squares.",
            [("2500", "2,500")],
        ),
        (
            "squares_json",
            "Write a JSON array of 80 objects, each with an id from 1 to 80 and that id squared.",
            [("6400",)],
        ),
    ]
    plain = [
        Case("streaming", name, prompt, tuple(Contains(*said) for said in checks))
        for name, prompt, checks in asked
    ]
    bulletin = Case(
        "streaming",
        "travel_bulletin",
        "Look up today's weather in Paris, Oslo, Tokyo, Cairo and Lima, then write a travel "
        f"bulletin of about 400 words with a paragraph on each city. {ended}",
        (Contains("Cairo"), Contains("31"), Contains("THE END")),
        tuple(World.catalog()),
        instructions=Case.working,
    )
    return [*plain, bulletin]
