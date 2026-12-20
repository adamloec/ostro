"""Volume: tool results of 20,000 to 120,000 characters, with the answer near their end."""

from tests.performance.cases import Case, Contains
from tests.performance.world import World


def cases() -> list[Case]:
    """Return the suite's cases."""
    found = "Find the {} of the X200 router manual and tell me its reset code."
    asked = [
        ("doc_20k", "What is the reset code in document DOC-21?", "7741"),
        ("doc_60k", "What is the reset code in document DOC-22?", "3092"),
        ("doc_120k", "What is the reset code in document DOC-23?", "5568"),
        ("search_short", found.format("short edition"), "7741"),
        ("search_full", found.format("full edition"), "3092"),
        ("search_appendices", found.format("edition with appendices"), "5568"),
    ]
    tools = tuple(World.catalog())
    return [
        Case("volume", name, prompt, (Contains(code),), tools, instructions=Case.working)
        for name, prompt, code in asked
    ]
