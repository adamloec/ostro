"""Structured: answers that must fit a typed model, nested ones and lists among them."""

from typing import Literal

from pydantic import BaseModel, Field

from tests.performance.cases import Case, Matches
from tests.performance.world import World


class Weather(BaseModel):
    """A city's weather today."""

    city: str = Field(description="The city's name.")
    celsius: int = Field(description="The temperature in degrees Celsius.")
    sky: str = Field(description="The sky, in the forecast's own word.")


class Line(BaseModel):
    """One line of an order."""

    sku: str = Field(description="The product's SKU, such as SKU-1001.")
    quantity: int = Field(description="How many units.")


class Order(BaseModel):
    """An order's lines and total."""

    order: str = Field(description="The order's id, such as ORD-0042.")
    lines: list[Line] = Field(description="Each line of the order, in the order listed.")
    total: float = Field(description="The total, in USD.")


class Person(BaseModel):
    """An employee, their team and their manager."""

    name: str = Field(description="The employee's full name.")
    team: str = Field(description="The employee's team.")
    manager: str = Field(description="The manager's full name.")


class Heat(BaseModel):
    """How hot a city is today."""

    city: str = Field(description="The city's name.")
    level: Literal["hot", "mild", "cold"] = Field(
        description="hot at 25C or more, cold below 10C, and mild between.",
    )


def cases() -> list[Case]:
    """Return the suite's cases."""
    asked: list[tuple[str, str, type[BaseModel], dict[str, object]]] = [
        (
            "paris_weather",
            "Report today's weather in Paris.",
            Weather,
            {"city": "Paris", "celsius": 18, "sky": "sunny"},
        ),
        (
            "mumbai_weather",
            "Report today's weather in Mumbai.",
            Weather,
            {"city": "Mumbai", "celsius": 29, "sky": "humid"},
        ),
        (
            "reykjavik_weather",
            "Report today's weather in Reykjavik.",
            Weather,
            {"city": "Reykjavik", "celsius": 2, "sky": "overcast"},
        ),
        (
            "order_47",
            "Summarize order ORD-0047.",
            Order,
            {
                "order": "ORD-0047",
                "lines": [{"sku": "SKU-1001", "quantity": 2}, {"sku": "SKU-1004", "quantity": 1}],
                "total": 137.0,
            },
        ),
        (
            "order_58",
            "Summarize order ORD-0058.",
            Order,
            {
                "order": "ORD-0058",
                "lines": [{"sku": "SKU-1001", "quantity": 1}, {"sku": "SKU-1003", "quantity": 2}],
                "total": 109.0,
            },
        ),
        (
            "order_19",
            "Summarize order ORD-0019.",
            Order,
            {"order": "ORD-0019", "lines": [{"sku": "SKU-1003", "quantity": 3}], "total": 75.0},
        ),
        (
            "dana_card",
            "Describe the employee Dana Ruiz.",
            Person,
            {"name": "Dana Ruiz", "team": "Platform", "manager": "Lee Park"},
        ),
        (
            "omar_card",
            "Describe the employee Omar Haddad.",
            Person,
            {"name": "Omar Haddad", "team": "Design", "manager": "Kim Ito"},
        ),
        ("cairo_heat", "How hot is Cairo today?", Heat, {"city": "Cairo", "level": "hot"}),
        ("denver_heat", "How hot is Denver today?", Heat, {"city": "Denver", "level": "cold"}),
    ]
    tools = tuple(World.catalog())
    return [
        Case("structured", name, prompt, (Matches(fields),), tools, output, Case.working)
        for name, prompt, output, fields in asked
    ]
