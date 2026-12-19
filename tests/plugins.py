"""Services and plugins the kernel tests share.

``Journal`` is a service the host provides at the root: plugins record what they did in it, so a
test can assert the order things happened in.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import partial

from pydantic import BaseModel

from ostro.kernel import BasePlugin, Call, Context, NoConfig, Query, Signal


class Journal:
    """Records what plugins and listeners did, in order."""

    def __init__(self) -> None:
        self.entries: list[str] = []

    def record(self, entry: str) -> None:
        """Append an entry."""
        self.entries.append(entry)

    async def note(self, label: str, event: object) -> None:
        """Append ``label`` and the event it heard; bind ``label`` with ``partial``."""
        self.entries.append(f"{label}: {event}")


class Greeter(ABC):
    """A service that greets someone by name."""

    @abstractmethod
    def greet(self, name: str) -> str:
        """Return a greeting for ``name``."""


class Polite(Greeter):
    """Greets with a fixed greeting."""

    def __init__(self, greeting: str) -> None:
        self.greeting = greeting

    def greet(self, name: str) -> str:
        """Return the greeting followed by the name."""
        return f"{self.greeting}, {name}"


@dataclass(frozen=True)
class Shouted(Signal):
    """A word someone shouted."""

    word: str


@dataclass(frozen=True)
class Whispered(Shouted):
    """A quieter kind of shout."""


@dataclass(frozen=True)
class Priced(Call[int]):
    """Asks for the price of an amount; wrappers may change either."""

    amount: int


@dataclass(frozen=True)
class Asked(Query[str]):
    """Asks for an explanation of a topic."""

    topic: str


class GreeterConfig(BaseModel):
    """How ``GreeterPlugin`` greets."""

    greeting: str = "Hello"


class GreeterPlugin(BasePlugin[GreeterConfig]):
    """Provides ``Greeter``, listens for ``Shouted`` and records its own cleanup."""

    requires = (Journal,)
    provides = (Greeter,)

    async def apply(self, ctx: Context, config: GreeterConfig) -> None:
        """Provide the greeter, listen and register a cleanup."""
        self._journal = ctx.get(Journal)
        self._journal.record("greeter applied")
        ctx.provide(Greeter, Polite(config.greeting))
        ctx.on(Shouted, self.heard)
        ctx.effect(partial(self._journal.record, "greeter disposed"))

    async def heard(self, signal: Shouted) -> None:
        """Record a shout."""
        self._journal.record(f"greeter heard {signal.word}")


class WelcomePlugin(BasePlugin[NoConfig]):
    """Uses ``Greeter``, so it waits for a plugin that provides one."""

    requires = (Journal, Greeter)

    async def apply(self, ctx: Context, config: NoConfig) -> None:
        """Greet Ada with whatever greeter is provided."""
        journal = ctx.get(Journal)
        journal.record(f"welcome applied: {ctx.get(Greeter).greet('Ada')}")
        ctx.effect(partial(journal.record, "welcome disposed"))
