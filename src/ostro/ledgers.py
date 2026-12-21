"""Spend ledgers — what runs spend across runs, kept against limits such as a user's or a team's.

An agent given a ledger checks it before each request to its model, and charges it with what the
reply cost. In a durable run both happen in the reply step, on the worker.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Any

from pydantic import BaseModel, Field

from ostro.lib.exceptions import LimitError
from ostro.messages import Usage


class BaseLedger(BaseModel, ABC):
    """Base for a spend ledger: what each scope a run spends in has spent, against its limit."""

    @abstractmethod
    async def check(self, deps: Any) -> None:
        """Refuse the next request of a run with ``deps`` when one of its scopes is spent.

        Raises:
            LimitError: A scope the run spends in has reached its limit.
        """

    @abstractmethod
    async def charge(self, deps: Any, usage: Usage) -> None:
        """Add what one reply of a run with ``deps`` cost to every scope the run spends in.

        ``usage`` carries its cost in US dollars. A reply that broke off is charged for what it
        used.
        """


class MemoryLedger(BaseLedger):
    """Keeps spending in memory, for tests and for a single process."""

    scopes: Callable[[Any], Sequence[str]] = Field(
        description="Returns the scopes a run spends in, given its deps, such as its user and "
        "its team.",
    )
    limits_usd: dict[str, float] = Field(
        default_factory=dict,
        description="The most each scope may spend, in US dollars. A scope without one is "
        "counted, not limited.",
    )
    spent_usd: dict[str, float] = Field(
        default_factory=dict, description="What each scope has spent, in US dollars.",
    )

    async def check(self, deps: Any) -> None:
        """Refuse the request when a scope has spent its limit.

        Raises:
            LimitError: A scope the run spends in has reached its limit.
        """
        for scope in self.scopes(deps):
            limit, spent = self.limits_usd.get(scope), self.spent_usd.get(scope, 0)
            if limit is not None and spent >= limit:
                raise LimitError(
                    f"{scope} has spent ${spent:.4f}, its limit of ${limit:g}",
                    context={"scope": scope, "limit_usd": limit, "spent_usd": spent},
                )

    async def charge(self, deps: Any, usage: Usage) -> None:
        """Add the reply's cost to each scope."""
        for scope in self.scopes(deps):
            self.spent_usd[scope] = self.spent_usd.get(scope, 0) + (usage.cost_usd or 0)
