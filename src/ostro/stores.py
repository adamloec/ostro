"""Transcript stores — where each session's conversation is kept between runs.

An agent given a store and a run given a session load the session's messages as the run's
history, and add each message the run produces as it completes.
"""

import asyncio
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, Field

from ostro.lib.exceptions import ConflictError
from ostro.messages import Message, Role, Text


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


class FileStore(BaseStore):
    """Keeps each session as a JSON Lines file, one message a line, only ever appended to."""

    directory: Path = Field(description="The folder the session files live in, made on first use.")

    def path(self, session: str) -> Path:
        """Return the file of ``session``.

        Raises:
            ValueError: The session id is not a plain name of letters, digits, ``.``, ``_`` and
                ``-``, so it cannot name a file outside the folder.
        """
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", session):
            raise ValueError(f"A session id is a plain name, not {session!r}")
        return self.directory / f"{session}.jsonl"

    async def load(self, session: str) -> list[Message]:
        """Read the session's file, or return no messages when it has none."""
        lines = await asyncio.to_thread(FileStore.read, self.path(session))
        return [Message.model_validate_json(line) for line in lines]

    async def append(self, session: str, messages: Sequence[Message], at: int) -> None:
        """Append the messages the session's file lacks, one line each.

        Raises:
            ConflictError: The session does not end where the run left it.
        """
        lines = [message.model_dump_json() for message in messages]
        await asyncio.to_thread(self.write, session, lines, at)

    @staticmethod
    def read(path: Path) -> list[str]:
        """Return the lines of ``path``, split at newlines alone: none when there is no file."""
        text = path.read_text() if path.exists() else ""
        return [line for line in text.split("\n") if line]

    def write(self, session: str, lines: list[str], at: int) -> None:
        """Append those of ``lines`` the session's file lacks, making its folder when missing.

        Raises:
            ConflictError: The session does not end where the run left it.
        """
        path = self.path(session)
        missing = BaseStore.missing(session, FileStore.read(path), lines, at)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as file:
            file.writelines(f"{line}\n" for line in missing)
