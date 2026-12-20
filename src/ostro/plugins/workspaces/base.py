"""The base of every workspace plugin: what a run's tools act on, its files and its shell."""

from abc import ABC, abstractmethod

from pydantic import BaseModel, Field

from ostro.kernel import BasePlugin, Context


class Execution(BaseModel):
    """What a command did."""

    exit_code: int | None = Field(
        description="The command's exit code, or None when it ran past its time and was stopped.",
    )
    output: str = Field(
        description="What it wrote to standard output and standard error, in the order written.",
    )


class BaseWorkspace[C: BaseModel](BasePlugin[C], ABC):
    """Base for a plugin that gives tools a place to act: files to read and write, and a shell.

    It provides itself as the ``BaseWorkspace`` service, so a workspace lists ``BaseWorkspace``
    in ``provides``, and a plugin whose tools act on one lists it in ``requires``. Tools written
    against it run unchanged on a folder on this machine, in a container, or in a benchmark's
    sandbox. Every path is relative to the workspace's root.
    """

    async def apply(self, ctx: Context, config: C) -> None:
        """Provide this plugin as the kernel's workspace."""
        ctx.provide(BaseWorkspace, self)

    @abstractmethod
    async def read(self, path: str) -> bytes:
        """Return the file at ``path``.

        Raises:
            ValueError: The path leads outside the workspace.
            FileNotFoundError: No file is there.
        """

    @abstractmethod
    async def write(self, path: str, data: bytes) -> None:
        """Write ``data`` to the file at ``path``, making its folders as needed.

        Raises:
            ValueError: The path leads outside the workspace.
        """

    @abstractmethod
    async def execute(self, command: str, timeout_seconds: float) -> Execution:
        """Run ``command`` in a shell at the workspace's root, and return what it did.

        A command still running after ``timeout_seconds`` is stopped, with all it started.
        """
