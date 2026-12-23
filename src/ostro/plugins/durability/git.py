"""Git — a project's files, kept so that a run whose worker is lost goes on with them on another."""

import asyncio
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import ClassVar
from urllib.parse import quote

from pydantic import BaseModel, Field, PrivateAttr

from ostro.lib.exceptions import GitError
from ostro.plugins.workspaces import LocalWorkspace


class GitProject(BaseModel):
    """A project in a git repository, whose files are kept on its remote as a run changes them.

    Each checkpoint is a commit of every file git does not ignore, committed or not, pushed to a
    ref of the run's own, ``refs/ostro/`` and its name. No branch on the remote is touched, and the
    folder's own index is not. Its first parent is the commit the folder was on, so what was
    committed there is kept too, and its second is the checkpoint before it. Changes inside
    submodules, files in Git LFS, and other branches are not kept.

    Attributes:
        remote: The remote it is kept on.
        kept: Where the checkpoints are, there and here.
        replaced: Where a folder's state is kept, here alone, before a checkpoint takes its place.
        author: Who checkpoints are by. git never asks for a password.
        tries: How many times a push is tried, a second apart, then two.
        ready: The file in the repository's own folder that says ``setup`` is done.
        index: The file there that lists what a checkpoint holds, in place of git's own.
    """

    remote: ClassVar[str] = "origin"
    kept: ClassVar[str] = "refs/ostro/"
    replaced: ClassVar[str] = "refs/ostro-replaced/"
    author: ClassVar[dict[str, str]] = {
        "GIT_AUTHOR_NAME": "Ostro",
        "GIT_AUTHOR_EMAIL": "ostro@localhost",
        "GIT_COMMITTER_NAME": "Ostro",
        "GIT_COMMITTER_EMAIL": "ostro@localhost",
        "GIT_TERMINAL_PROMPT": "0",
    }
    tries: ClassVar[int] = 3
    ready: ClassVar[str] = "ostro-ready"
    index: ClassVar[str] = "ostro-index"

    root: Path = Field(
        description="The folder the project is in on this worker, the top of its repository. "
        "One run works there at a time: the files are set to those of its checkpoint.",
    )
    url: str | None = Field(
        default=None,
        description="Where to clone the project from when the folder is not there. None needs it "
        "to be there.",
    )
    setup: str | None = Field(
        default=None,
        description="A shell command that makes what git ignores, such as installed packages. It "
        "runs once in each folder, with the checkpoint's files there.",
    )
    setup_seconds: float = Field(default=1800, description="How long ``setup`` may take.")

    _ref: str = PrivateAttr(default="")
    _tip: str = PrivateAttr(default="")
    _own: Path = PrivateAttr(default=Path())
    _saving: asyncio.Lock = PrivateAttr(default_factory=asyncio.Lock)

    async def git(self, *command: str, at: Path | None = None, index: bool = False) -> str:
        """Run a git command in the project, and return what it wrote.

        Args:
            *command: The command and its arguments.
            at: Another folder to run it in.
            index: Whether it works on the checkpoints' index, and not the folder's own.

        Raises:
            GitError: It failed.
        """
        own = {"GIT_INDEX_FILE": str(self._own / self.index)} if index else {}
        process = await asyncio.create_subprocess_exec(
            "git", *command,
            cwd=at or self.root,
            env={**os.environ, **self.author, **own},
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            said, failed = await process.communicate()
        finally:
            if process.returncode is None:
                process.kill()
        if process.returncode:
            told = failed.decode(errors="replace").strip()[-2000:]
            raise GitError(f"git {command[0]} failed: {told}", context={"output": told})
        return said.decode().strip()

    async def open(self, name: str) -> None:
        """Set the folder up for the run ``name``: as its latest checkpoint has it, if it has one.

        A folder that is not there is cloned. For a new name, the folder as it is becomes the first
        checkpoint. What a killed command left locked is unlocked.

        Raises:
            GitError: The folder is no repository and there is nowhere to clone it from, or git or
                ``setup`` failed.
        """
        if not (self.root / ".git").exists():
            await self.clone()
        self._own = Path(await self.git("rev-parse", "--absolute-git-dir"))
        for lock in ("index.lock", "HEAD.lock", f"{self.index}.lock"):
            (self._own / lock).unlink(missing_ok=True)
        self._ref = self.kept + quote(name, safe="")
        self._tip = await self.pushed()
        if self._tip:
            await self.git("fetch", "--quiet", "--no-tags", self.remote, self._ref)
            await self.restore(self._tip)
        else:
            await self.save("")
        if self.setup is not None and not (self._own / self.ready).exists():
            workspace = LocalWorkspace(root=self.root)
            done = await workspace.execute(self.setup, self.setup_seconds)
            if done.exit_code != 0:
                raise GitError(
                    f"The project's setup failed: {done.output[-2000:]}",
                    context={"output": done.output[-2000:]},
                )
            (self._own / self.ready).touch()

    async def clone(self) -> None:
        """Clone the project beside its folder, then put it there whole.

        Raises:
            GitError: There is nowhere to clone it from, or it could not be.
        """
        if self.url is None:
            raise GitError(f"{self.root} is not the top of a git repository, and has no url")
        beside = self.root.with_name(f".{self.root.name}-{uuid.uuid4().hex}")
        beside.parent.mkdir(parents=True, exist_ok=True)
        try:
            await self.git("clone", "--quiet", self.url, str(beside), at=beside.parent)
            beside.rename(self.root)
        except OSError as error:
            raise GitError(f"{self.root} is in the way of a clone: {error}") from error
        finally:
            shutil.rmtree(beside, ignore_errors=True)

    async def pushed(self) -> str:
        """Return the run's latest checkpoint on the remote, or nothing when it has none."""
        return (await self.git("ls-remote", self.remote, self._ref)).partition("\t")[0]

    async def commit(self, step: str) -> str:
        """Commit the folder as it is, on no branch, and return the commit.

        Args:
            step: What made the changes, to know it by if it is done again.
        """
        index, own = self._own / self.index, self._own / "index"
        if not index.exists() and own.exists():
            shutil.copyfile(own, index)
        await self.git("add", "--all", index=True)
        tree = await self.git("write-tree", index=True)
        head = await self.git("rev-parse", "--verify", "HEAD")
        branch = await self.git("rev-parse", "--symbolic-full-name", "HEAD")
        before = ["-p", self._tip] if self._tip else []
        said = f"Checkpoint of a run\n\nOn: {branch}\nStep: {step}"
        return await self.git("commit-tree", tree, "-p", head, *before, "-m", said)

    async def noted(self, commit: str, what: str) -> str:
        """Return what a checkpoint's message notes as ``what``."""
        lines = (await self.git("log", "-1", "--format=%B", commit)).splitlines()
        found = (line.partition(":")[2] for line in lines if line.startswith(f"{what}:"))
        return next(found, "").strip()

    async def same(self, one: str, other: str) -> bool:
        """Return whether two checkpoints hold the same files, on the same commit and branch."""
        states = [
            (
                await self.git("rev-parse", f"{commit}^{{tree}}", f"{commit}^1"),
                await self.noted(commit, "On"),
            )
            for commit in (one, other)
        ]
        return states[0] == states[1]

    async def save(self, step: str) -> None:
        """Keep the folder as it is on the remote, unless its latest checkpoint has it already.

        Args:
            step: What made the changes, to know it by if it is done again.

        Raises:
            GitError: It could not be pushed, or another worker has taken the run over.
        """
        async with self._saving:
            commit = await self.commit(step)
            if self._tip and await self.same(commit, self._tip):
                return
            pushing = [
                "push", "--quiet", "--no-verify", f"--force-with-lease={self._ref}:{self._tip}",
                self.remote, f"{commit}:{self._ref}",
            ]
            for last in range(self.tries):
                try:
                    await self.git(*pushing)
                    break
                except GitError:
                    if last == self.tries - 1:
                        raise
                    await asyncio.sleep(last + 1)
                    if await self.pushed() == commit:
                        break
            self._tip = commit

    async def undo(self, step: str) -> None:
        """Take back what ``step`` changed, if the latest checkpoint is of it, to do it again."""
        async with self._saving:
            if self._tip and await self.noted(self._tip, "Step") == step:
                await self.restore(f"{self._tip}^2")

    async def restore(self, checkpoint: str) -> None:
        """Set the folder to a checkpoint: its files, commit and branch. What git ignores stays.

        What was there is kept under ``replaced`` first, when it differs.
        """
        now = await self.commit("")
        if await self.same(now, checkpoint):
            return
        await self.git("update-ref", f"{self.replaced}{time.time_ns()}", now)
        head = await self.git("rev-parse", f"{checkpoint}^1")
        branch = await self.noted(checkpoint, "On")
        if branch != "HEAD":
            await self.git("symbolic-ref", "HEAD", branch)
            await self.git("update-ref", branch, head)
        else:
            await self.git("update-ref", "--no-deref", "HEAD", head)
        await self.git("read-tree", "--reset", "-u", checkpoint)
        await self.git("clean", "--force", "-d", "--quiet")
        await self.git("reset", "--quiet")
