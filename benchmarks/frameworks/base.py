"""The base of every framework adapter, the model it runs, and what a run reports."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import httpx2

from benchmarks.cases import Case
from ostro.messages import Usage
from ostro.providers import Anthropic, OpenAI, Price


@dataclass(frozen=True)
class Model:
    """The model every framework runs a case on.

    Attributes:
        vendor: Whose API serves it.
        name: The vendor's id for it.
        api_key: The key to the vendor's API.
        transport: What sends the requests: the network when None, or recorded replies.
    """

    vendor: Literal["anthropic", "openai"]
    name: str
    api_key: str
    transport: httpx2.AsyncBaseTransport | None = None

    @property
    def label(self) -> str:
        """The model as reports name it: vendor and id."""
        return f"{self.vendor}:{self.name}"

    @property
    def price(self) -> Price | None:
        """Its price, from Ostro's table, so every framework's cost is priced alike."""
        table = Anthropic.prices if self.vendor == "anthropic" else OpenAI.prices
        return table.get(self.name)


@dataclass(frozen=True)
class Outcome:
    """What one run of a case came back with.

    Attributes:
        output: The answer.
        requests: How many requests the run sent the model.
        tool_calls: How many calls the model made to the case's own tools.
        usage: The tokens the run used, counted the way Ostro counts them.
    """

    output: Any
    requests: int
    tool_calls: int
    usage: Usage


class BaseFramework(ABC):
    """An agent framework under test.

    Attributes:
        name: How reports name it.
    """

    name: ClassVar[str]

    @abstractmethod
    async def solve(self, case: Case, model: Model) -> Outcome:
        """Run ``case`` on ``model`` the way the framework's own documentation does, streaming.

        It goes on from the case's earlier turns, built in the framework's own message types, and
        sends its requests through ``model.transport``, on an HTTP client it closes at the end.
        """
