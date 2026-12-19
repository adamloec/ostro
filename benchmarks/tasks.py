"""The tasks every framework is given, and how each answer is checked."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, ClassVar

from pydantic import BaseModel, Field
from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import Contains, EqualsExpected


@dataclass(frozen=True)
class Task:
    """One job: what the user asks, the tools that may help, and the answer's type.

    Attributes:
        prompt: What the user asks.
        tools: Plain async functions, whose names, docstrings and annotations describe them.
            Each framework makes its own tools of them.
        output: The type of the answer: str, or a pydantic model the answer must fit.
    """

    prompt: str
    tools: list[Callable[..., Awaitable[str]]] = field(default_factory=list)
    output: type[Any] = str


class Report(BaseModel):
    """A city's weather, for the typed-output task."""

    city: str = Field(description="The city's name, as the user wrote it.")
    celsius: int = Field(description="The temperature in degrees Celsius.")


class World:
    """The cities, forecasts and orders the tools look up. Every answer is fixed."""

    cities: ClassVar[dict[str, str]] = {"paris": "city_042", "oslo": "city_007"}
    forecasts: ClassVar[dict[str, str]] = {
        "city_042": "18C and sunny",
        "city_007": "-4C and snowing",
    }
    orders: ClassVar[dict[str, str]] = {
        "ORD-0012": "Shipped on December 18, arriving December 22.",
    }

    @staticmethod
    async def city_id(name: str) -> str:
        """Find a city's id by its name. Forecasts take the id, not the name."""
        if name.lower() not in World.cities:
            raise ValueError(f"No city is named {name}")
        return World.cities[name.lower()]

    @staticmethod
    async def forecast(city: str) -> str:
        """Get today's forecast for a city, by the id city_id returns."""
        if city not in World.forecasts:
            raise ValueError(f"No city has the id {city}. Find it with city_id first.")
        return World.forecasts[city]

    @staticmethod
    async def order_status(order_id: str) -> str:
        """Look up where an order is."""
        if order_id not in World.orders:
            raise ValueError(
                f"No order has the id {order_id!r}. An order's id is ORD- and its number in four "
                "digits: order 42 is ORD-0042.",
            )
        return World.orders[order_id]


def dataset() -> Dataset[Task, Any, None]:
    """Return the tasks, each with the checks its answer must pass."""
    weather = [World.city_id, World.forecast]
    return Dataset(
        name="tasks",
        cases=[
            Case(
                name="no_tools",
                inputs=Task(prompt="Reply with the single word: ready"),
                evaluators=(Contains("ready", case_sensitive=False),),
            ),
            Case(
                name="two_steps",
                inputs=Task(prompt="What is the weather in Paris today?", tools=weather),
                evaluators=(Contains("18"), Contains("sunny", case_sensitive=False)),
            ),
            Case(
                name="parallel",
                inputs=Task(
                    prompt="Which is warmer today, Paris or Oslo? Give both temperatures.",
                    tools=weather,
                ),
                evaluators=(Contains("18"), Contains("-4"), Contains("Paris")),
            ),
            Case(
                name="typed_output",
                inputs=Task(prompt="Report the weather in Oslo.", tools=weather, output=Report),
                expected_output=Report(city="Oslo", celsius=-4),
                evaluators=(EqualsExpected(),),
            ),
            Case(
                name="recovers_from_errors",
                inputs=Task(prompt="Where is my order 12?", tools=[World.order_status]),
                evaluators=(Contains("December 22"),),
            ),
        ],
    )
