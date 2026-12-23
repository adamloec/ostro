"""Spend ledgers — what runs spend across runs, kept against limits such as a user's or a team's.

An agent given a ledger checks it before each request to its model, and charges it with what the
reply cost, for each of the agent's scopes. In a durable run both happen in the reply step, on the
worker.
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence

from pydantic import BaseModel

from ostro.core.messages import Usage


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
