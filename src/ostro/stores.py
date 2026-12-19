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

from ostro.messages import Message


class BaseStore(BaseModel, ABC):
    """Base for a transcript store: each session's messages, in the order they were added."""

    @abstractmethod
    async def load(self, session: str) -> list[Message]:
        """Return the session's messages, oldest first: none for a session not seen before."""

    @abstractmethod
    async def append(self, session: str, messages: Sequence[Message]) -> None:
        """Add ``messages`` to the end of the session."""


class MemoryStore(BaseStore):
    """Keeps sessions in memory, for tests and for a process that need not remember."""

    sessions: dict[str, list[Message]] = Field(
        default_factory=dict, description="Each session's messages, by session id.",
    )

    async def load(self, session: str) -> list[Message]:
        """Return a copy of the session's messages."""
        return [message.model_copy(deep=True) for message in self.sessions.get(session, [])]

    async def append(self, session: str, messages: Sequence[Message]) -> None:
        """Add copies of ``messages`` to the session."""
        kept = self.sessions.setdefault(session, [])
        kept.extend(message.model_copy(deep=True) for message in messages)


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
        path = self.path(session)
        text = await asyncio.to_thread(path.read_text) if path.exists() else ""
        return [Message.model_validate_json(line) for line in text.splitlines() if line]

    async def append(self, session: str, messages: Sequence[Message]) -> None:
        """Append ``messages`` to the session's file, one line each."""
        lines = "".join(message.model_dump_json() + "\n" for message in messages)
        await asyncio.to_thread(FileStore.write, self.path(session), lines)

    @staticmethod
    def write(path: Path, lines: str) -> None:
        """Append ``lines`` to ``path``, making its folder when it is missing."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as file:
            file.write(lines)
