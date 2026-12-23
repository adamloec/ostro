"""Storage in files: conversations, each a file of its own."""

import asyncio
import re
from collections.abc import Sequence
from pathlib import Path

from pydantic import Field

from ostro.core.messages import Message
from ostro.core.store import BaseStore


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

    async def delete(self, session: str) -> None:
        """Delete the session's file."""
        await asyncio.to_thread(self.path(session).unlink, missing_ok=True)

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
