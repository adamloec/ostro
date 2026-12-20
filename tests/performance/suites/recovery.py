"""Recovery: tools that refuse malformed input, and say how to fix it."""

from tests.performance.cases import Case, Contains
from tests.performance.world import World


def cases() -> list[Case]:
    """Return the suite's cases."""
    asked = [
        ("order_47", "What is in my order 47?", Contains("headphones")),
        ("order_19", "What is in my order 19?", Contains("mouse")),
        ("order_23_cost", "What did order 23 cost?", Contains("240")),
        ("ticker_acme", "What is the share price for the ticker acme?", Contains("142.5")),
        ("ticker_hool", "Look up the share price of the ticker hool.", Contains("305")),
        ("calendar_words", "What is on my calendar on December 21, 2026?", Contains("Dentist")),
        ("calendar_short", "What is on my calendar on Dec 23 2026?", Contains("Globex")),
        ("city_typo", "What is the weather in Pariss today?", Contains("18")),
        ("city_typo_air", "What is the air quality in Nairobbi?", Contains("45")),
        ("unit_names", "Convert 100 miles into kilometers.", Contains("160.9")),
    ]
    tools = tuple(World.catalog())
    return [
        Case("recovery", name, prompt, (check,), tools, instructions=Case.fixing)
        for name, prompt, check in asked
    ]
