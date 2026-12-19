"""Cases: one task every framework runs, and the checks its answer must pass."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, ClassVar


@dataclass(frozen=True)
class Contains:
    """Passes when the answer, as text, holds any of ``texts``, case ignored."""

    texts: tuple[str, ...]

    def __init__(self, *texts: str) -> None:
        """Take the texts, any of which passes."""
        object.__setattr__(self, "texts", texts)

    @property
    def name(self) -> str:
        """How reports name the check."""
        return "says " + " or ".join(repr(text) for text in self.texts)

    def passes(self, answer: Any) -> bool:
        """Return whether the answer holds one of the texts."""
        said = str(answer).lower()
        return any(text.lower() in said for text in self.texts)


@dataclass(frozen=True)
class Lacks:
    """Passes when the answer, as text, does not hold ``text``, case ignored."""

    text: str

    @property
    def name(self) -> str:
        """How reports name the check."""
        return f"never says {self.text!r}"

    def passes(self, answer: Any) -> bool:
        """Return whether the answer leaves the text out."""
        return self.text.lower() not in str(answer).lower()


@dataclass(frozen=True)
class Matches:
    """Passes when a typed answer has every field in ``fields``.

    Text compares with case and surrounding space ignored, numbers to the cent, and lists item by
    item, each a dict of the fields its item must have.
    """

    fields: dict[str, Any]

    @property
    def name(self) -> str:
        """How reports name the check."""
        return f"has {self.fields}"

    def passes(self, answer: Any) -> bool:
        """Return whether the answer has every field."""
        return Matches.same(answer, self.fields)

    @staticmethod
    def same(got: Any, want: Any) -> bool:
        """Return whether ``got`` matches ``want``, by the rules above."""
        if isinstance(want, dict):
            fields = got if isinstance(got, dict) else vars(got) if hasattr(got, "__dict__") else {}
            return all(Matches.same(fields.get(key), value) for key, value in want.items())
        if isinstance(want, list):
            return (
                isinstance(got, list)
                and len(got) == len(want)
                and all(Matches.same(item, wanted) for item, wanted in zip(got, want, strict=True))
            )
        if isinstance(want, str):
            return isinstance(got, str) and got.strip().lower() == want.lower()
        if isinstance(want, int | float) and not isinstance(want, bool):
            return isinstance(got, int | float) and abs(got - want) < 0.01
        return got == want


type Check = Contains | Lacks | Matches
"""A check an answer must pass."""


@dataclass(frozen=True)
class Case:
    """One task: what the user asks, what the agent works with, and the checks on its answer.

    Attributes:
        working: The instructions every case with tools runs under.
        fixing: The instructions of cases whose tools refuse malformed input.
        suite: The suite the case belongs to.
        name: The case's name, unique within its suite.
        prompt: What the user asks.
        checks: What the answer must pass.
        tools: Plain async functions every framework makes its own tools of.
        output: The answer's type: str, or a pydantic model it must fit.
        instructions: The system prompt.
        history: Earlier turns, each a question and its answer, the run goes on from.
    """

    working: ClassVar[str] = (
        "Answer the user's question with the tools. Never ask the user for anything."
    )
    fixing: ClassVar[str] = (
        "Answer the user's question with the tools. When a tool says its input is wrong, fix "
        "the input and call it again. Never ask the user for anything."
    )

    suite: str
    name: str
    prompt: str
    checks: tuple[Check, ...]
    tools: tuple[Callable[..., Awaitable[str]], ...] = ()
    output: type[Any] = str
    instructions: str = ""
    history: tuple[tuple[str, str], ...] = ()

    @property
    def key(self) -> str:
        """The case's suite and name, which reports and recordings use."""
        return f"{self.suite}.{self.name}"
