"""Basics: questions with no tools, for the cost of one plain reply."""

from tests.performance.cases import Case, Contains


def cases() -> list[Case]:
    """Return the suite's cases."""
    asked = [
        ("ready", "Reply with the single word: ready", "ready"),
        ("multiply", "What is 17 times 23? Reply with just the number.", "391"),
        ("capital", "Name the capital of Japan in one word.", "Tokyo"),
        ("backwards", "Spell the word banana backwards, in lowercase only.", "ananab"),
        ("leap_year", "How many days are in a leap year? Reply with just the number.", "366"),
        ("french", "Write the word yes in French, in lowercase.", "oui"),
        ("gold", "What is the chemical symbol for gold?", "Au"),
        ("divide", "What is 100 divided by 4? Reply with just the number.", "25"),
    ]
    return [Case("basics", name, prompt, (Contains(said),)) for name, prompt, said in asked]
