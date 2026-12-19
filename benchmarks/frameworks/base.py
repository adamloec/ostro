"""The base of every framework adapter, the model it runs, and what a run reports."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import httpx2
from pydantic_evals import increment_eval_metric

from benchmarks.tasks import Task
from ostro.messages import Usage
from ostro.providers import Anthropic, OpenAI, Price


@dataclass(frozen=True)
class Model:
    """The model every framework runs a task on.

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
    def price(self) -> Price | None:
        """Its price, from Ostro's table, so every framework's cost is priced alike."""
        table = Anthropic.prices if self.vendor == "anthropic" else OpenAI.prices
        return table.get(self.name)


@dataclass(frozen=True)
class Outcome:
    """What one run of a task came back with.

    Attributes:
        output: The answer.
        requests: How many requests the run sent the model.
        usage: The tokens the run used, counted the way Ostro counts them.
    """

    output: Any
    requests: int
    usage: Usage


class BaseFramework(ABC):
    """An agent framework under test.

    Attributes:
        name: How reports name it.
    """

    name: ClassVar[str]

    @abstractmethod
    async def solve(self, task: Task, model: Model, history: Sequence[Any] = ()) -> Outcome:
        """Run ``task`` on ``model`` the way the framework's own documentation does.

        Args:
            task: The task.
            model: The model, and what sends its requests.
            history: Earlier messages to go on from, in the framework's own form.
        """

    @abstractmethod
    def conversation(self, messages: int) -> list[Any]:
        """Return an earlier conversation of ``messages`` messages, in the framework's form.

        The messages take turns: a question, then its answer.
        """

    async def attempt(self, model: Model, task: Task) -> Any:
        """Run ``task`` for pydantic-evals: return the answer, and record what the run used."""
        outcome = await self.solve(task, model)
        usage = outcome.usage
        increment_eval_metric("requests", outcome.requests)
        increment_eval_metric(
            "input_tokens", usage.input_tokens + usage.cache_read_tokens + usage.cache_write_tokens,
        )
        increment_eval_metric("output_tokens", usage.output_tokens)
        if model.price is not None:
            increment_eval_metric("cost_usd", model.price.cost(usage))
        return outcome.output
