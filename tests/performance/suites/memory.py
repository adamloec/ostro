"""Memory: a fact said early in a long conversation, asked for at its end."""

from tests.performance.cases import Case, Contains


def conversation(turns: int, fact: tuple[str, str]) -> tuple[tuple[str, str], ...]:
    """Return ``turns`` earlier questions and answers, the second of them saying ``fact``."""
    filler = [
        (
            f"Give me a one-line fact about the number {turn}.",
            f"{turn} is the number after {turn - 1}.",
        )
        for turn in range(turns)
    ]
    filler[1] = fact
    return tuple(filler)


def cases() -> list[Case]:
    """Return the suite's cases: each fact, asked after 5, 20, 50 and 100 earlier turns."""
    facts = [
        (
            "locker",
            ("Remember this: my locker code is 4417.", "Noted: your locker code is 4417."),
            "What is my locker code?",
            "4417",
        ),
        (
            "sister",
            ("Remember this: my sister is called Marisol.", "Noted: your sister is Marisol."),
            "What is my sister called?",
            "Marisol",
        ),
    ]
    return [
        Case(
            "memory",
            f"{name}_{turns}",
            asked,
            (Contains(answer),),
            history=conversation(turns, fact),
        )
        for name, fact, asked, answer in facts
        for turns in (5, 20, 50, 100)
    ]
