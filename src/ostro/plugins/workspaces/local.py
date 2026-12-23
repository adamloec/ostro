"""A workspace in a folder on this machine."""

import asyncio
import os
import signal
from contextlib import suppress
from pathlib import Path
from typing import ClassVar

from pydantic import Field

from ostro.plugins.workspaces.base import BaseWorkspace, Execution


class ShellProtocol(asyncio.SubprocessProtocol):
    """Hears what a shell writes, and when it exits, whatever it left running.

    ``Process.wait`` returns only once the output is closed, which a process the shell started in
    the background keeps open.

    Attributes:
        output: What it and all it started have written.
        exited: Set once the shell itself has exited.
        closed: Set once nothing it started can write any more.
    """

    def __init__(self) -> None:
        """Start with nothing heard."""
        self.output = bytearray()
        self.exited, self.closed = asyncio.Event(), asyncio.Event()

    def pipe_data_received(self, fd: int, data: bytes) -> None:
        """Keep what was written."""
        self.output += data

    def process_exited(self) -> None:
        """Note that the shell has exited."""
        self.exited.set()

    def connection_lost(self, exc: Exception | None) -> None:
        """Note that the output is closed."""
        self.closed.set()


class LocalWorkspace(BaseWorkspace):
    """A folder on this machine, and a shell in it.

    Paths are confined to the folder, links resolved, so no path reaches outside it. Commands are
    not confined: they run as this process's user, and can reach whatever it can. Each runs in a
    process group of its own, ended when its shell exits or its time runs out, so nothing it
    started in the background outlives it, but for a process that moved to a session of its own.

    Attributes:
        grace: How long, in seconds, such a process may still hold the output open.
    """

    provides: ClassVar[tuple[type, ...]] = (BaseWorkspace,)
    grace: ClassVar[float] = 1

    root: Path = Field(
        description="The folder every path is relative to and every command runs in. A path "
        "that leads outside it is refused.",
    )

    def path(self, path: str) -> Path:
        """Return where ``path`` leads inside the root.

        Raises:
            ValueError: It leads outside the root.
        """
        root = self.root.resolve()
        found = (root / path).resolve()
        if not found.is_relative_to(root):
            raise ValueError(f"{path} is outside the workspace")
        return found

    async def read(self, path: str) -> bytes:
        """Return the file at ``path``, read in a thread."""
        return await asyncio.to_thread(self.path(path).read_bytes)

    async def write(self, path: str, data: bytes) -> None:
        """Write ``data`` to the file at ``path`` in a thread, making its folders as needed."""
        target = self.path(path)
        await asyncio.to_thread(target.parent.mkdir, parents=True, exist_ok=True)
        await asyncio.to_thread(target.write_bytes, data)

    async def execute(self, command: str, timeout_seconds: float) -> Execution:
        """Run ``command`` in a shell at the root, reading its output as it comes."""
        process, shell = await asyncio.get_running_loop().subprocess_shell(
            ShellProtocol,
            command,
            cwd=self.root,
            stdin=None,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,
        )
        code = None
        try:
            async with asyncio.timeout(timeout_seconds):
                await shell.exited.wait()
            code = process.get_returncode()
        except TimeoutError:
            pass
        finally:
            with suppress(ProcessLookupError):
                os.killpg(process.get_pid(), signal.SIGKILL)
        with suppress(TimeoutError):
            await asyncio.wait_for(shell.closed.wait(), self.grace)
        process.close()
        return Execution(exit_code=code, output=shell.output.decode(errors="replace"))
