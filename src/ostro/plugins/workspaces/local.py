"""A workspace in a folder on this machine."""

import asyncio
import os
import signal
from contextlib import suppress
from pathlib import Path
from typing import ClassVar

from pydantic import BaseModel, Field

from ostro.plugins.workspaces.base import BaseWorkspace, Execution


class LocalWorkspaceConfig(BaseModel):
    """The folder a local workspace is."""

    root: Path = Field(
        description="The folder every path is relative to and every command runs in. A path "
        "that leads outside it is refused.",
    )


class LocalWorkspace(BaseWorkspace[LocalWorkspaceConfig]):
    """A folder on this machine, and a shell in it.

    Paths are confined to the folder, links resolved, so no path reaches outside it. Commands are
    not confined: they run as this process's user, and can reach whatever it can. Each runs in a
    process group of its own, ended when its shell exits or its time runs out, so nothing it
    started in the background outlives it.
    """

    provides: ClassVar[tuple[type, ...]] = (BaseWorkspace,)

    def path(self, path: str) -> Path:
        """Return where ``path`` leads inside the root.

        Raises:
            ValueError: It leads outside the root.
        """
        root = self.config.root.resolve()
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
        process = await asyncio.create_subprocess_shell(
            command,
            cwd=self.config.root,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,
        )
        talking = asyncio.ensure_future(process.communicate())
        try:
            exiting = asyncio.ensure_future(process.wait())
            exited, _ = await asyncio.wait([exiting], timeout=timeout_seconds)
        finally:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
        output, _ = await talking
        code = process.returncode if exited else None
        return Execution(exit_code=code, output=output.decode(errors="replace"))
