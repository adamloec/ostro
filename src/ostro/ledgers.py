"""Spend ledgers — what runs spend across runs, kept against limits such as a user's or a team's.

An agent given a ledger checks it before each request to its model, and charges it with what the
reply cost, for each of the agent's scopes. In a durable run both happen in the reply step, on the
worker.
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence

from pydantic import BaseModel, Field

from ostro.lib.exceptions import LimitError
from ostro.messages import Usage


class BaseLedger(BaseModel, ABC):
    """Base for a spend ledger: what each scope has spent, such as a user, against its limit."""

    @abstractmethod
    async def check(self, scopes: Sequence[str]) -> None:
        """Refuse the next request of an agent with ``scopes`` when one of them is spent.

        Raises:
            LimitError: A scope has reached its limit.
        """

    @abstractmethod
    async def charge(self, scopes: Sequence[str], usage: Usage) -> None:
        """Add what one reply cost to each of ``scopes``.

        ``usage`` carries its cost in US dollars. A reply that broke off is charged for what it
        used.
        """


class MemoryLedger(BaseLedger):
    """Keeps spending in memory, for tests and for a single process."""

    limits_usd: dict[str, float] = Field(
        default_factory=dict,
        description="The most each scope may spend, in US dollars. A scope without one is "
        "counted, not limited.",
    )
    spent_usd: dict[str, float] = Field(
        default_factory=dict, description="What each scope has spent, in US dollars.",
    )

    async def check(self, scopes: Sequence[str]) -> None:
        """Refuse the request when a scope has spent its limit.

        Raises:
            LimitError: A scope has reached its limit.
        """
        for scope in scopes:
            limit, spent = self.limits_usd.get(scope), self.spent_usd.get(scope, 0)
            if limit is not None and spent >= limit:
                raise LimitError(
                    f"{scope} has spent ${spent:.4f}, its limit of ${limit:g}",
                    context={"scope": scope, "limit_usd": limit, "spent_usd": spent},
                )

    async def charge(self, scopes: Sequence[str], usage: Usage) -> None:
        """Add the reply's cost to each scope."""
        for scope in scopes:
            self.spent_usd[scope] = self.spent_usd.get(scope, 0) + (usage.cost_usd or 0)
