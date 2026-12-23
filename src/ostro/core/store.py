"""Transcript stores — where each session's conversation is kept between runs.

An agent given a store and a run given a session load the session's messages as the run's
history, and add each message the run produces as it completes.
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence

from pydantic import BaseModel

from ostro.core.messages import Message, Role, Text
from ostro.lib.exceptions import ConflictError


class BaseStore(BaseModel, ABC):
    """Base for a transcript store: each session's messages, in order, at places counted from 0."""

    @abstractmethod
    async def load(self, session: str) -> list[Message]:
        """Return the session's messages, oldest first: none for a session not seen before."""

    @abstractmethod
    async def append(self, session: str, messages: Sequence[Message], at: int) -> None:
        """Add ``messages`` to the end of the session, the first at place ``at``.

        A message the session already holds at its place is left as it is, so a write that is
        made twice adds nothing the second time.

        Raises:
            ConflictError: The session does not end where the run left it: it holds other
                messages from ``at`` on, or fewer than ``at``.
        """

    @abstractmethod
    async def delete(self, session: str) -> None:
        """Delete the session for good. One not seen before is left as it is."""

    async def keep_text(self, handle: str, text: str) -> None:
        """Keep ``text`` whole under ``handle``, as a session of its own that holds one message."""
        await self.append(handle, [Message(role=Role.USER, parts=[Text(text=text)])], at=0)

    async def read_text(self, handle: str) -> str:
        """Return the text kept under ``handle``.

        Raises:
            ValueError: Nothing is kept under it.
        """
        kept = await self.load(handle)
        if not kept:
            raise ValueError(f"Nothing is kept as {handle}")
        return kept[0].text

    @staticmethod
    def missing[T](session: str, held: Sequence[T], added: Sequence[T], at: int) -> Sequence[T]:
        """Return what of ``added`` a session holding ``held`` lacks, for ``append`` to write.

        Args:
            session: The session, for the error to name.
            held: What the session holds, in any form that compares equal when it is the same.
            added: What is to be added, in the same form.
            at: The place the first of ``added`` goes.

        Raises:
            ConflictError: The session does not end where the run left it.
        """
        there = held[at : at + len(added)]
        if len(held) < at or there != added[: len(there)]:
            raise ConflictError(
                f"Another run wrote to session {session}: place {at} is not where it ends",
                context={"session": session, "place": at},
            )
        return added[len(there) :]
