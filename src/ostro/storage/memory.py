"""Storage in memory: conversations and spending, for tests and for a single process."""

from collections.abc import Sequence

from pydantic import Field

from ostro.core.ledger import BaseLedger
from ostro.core.messages import Message, Usage
from ostro.core.store import BaseStore
from ostro.lib.exceptions import LimitError


class MemoryStore(BaseStore):
    """Keeps sessions in memory, for tests and for a process that need not remember."""

    sessions: dict[str, list[Message]] = Field(
        default_factory=dict, description="Each session's messages, by session id.",
    )

    async def load(self, session: str) -> list[Message]:
        """Return a copy of the session's messages."""
        return [message.model_copy(deep=True) for message in self.sessions.get(session, [])]

    async def append(self, session: str, messages: Sequence[Message], at: int) -> None:
        """Add copies of the messages the session lacks.

        Raises:
            ConflictError: The session does not end where the run left it.
        """
        held = self.sessions.setdefault(session, [])
        missing = BaseStore.missing(session, held, list(messages), at)
        held.extend(message.model_copy(deep=True) for message in missing)

    async def delete(self, session: str) -> None:
        """Forget the session."""
        self.sessions.pop(session, None)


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
