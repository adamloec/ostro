"""The coding harness: tools an agent works in a repository with, and how it is told to work."""

import shlex
from collections.abc import Awaitable, Callable
from pathlib import Path, PurePosixPath
from typing import Annotated, ClassVar

from pydantic import BaseModel, Field

from ostro.agent import ListInstructions
from ostro.kernel import BasePlugin, Context
from ostro.plugins.workspaces import BaseWorkspace
from ostro.skills import ListSkills, Skill
from ostro.tools import ListTools, Tool


class CodingConfig(BaseModel):
    """How long a command may run, and how much of its output the model reads."""

    timeout_seconds: float = Field(
        default=300,
        description="How long a command may run before it is stopped.",
    )
    output_chars: int = Field(
        default=30_000,
        description="The most of a command's output the model reads: its start and its end, "
        "with how much was cut between them.",
    )


class Coding(BasePlugin[CodingConfig]):
    """A coding harness: tools that read, search, change and run what is in a workspace.

    Loaded beside a workspace, it gives every run in the kernel its tools, its skills, and its
    prompt ahead of the agent's own instructions, then the workspace's ``AGENTS.md`` when there
    is one. Every path is relative to the workspace's root, and glob and grep refuse one that
    leads outside it. read, glob and grep only read, so ``Approvals`` runs them in every mode.

    Attributes:
        requires: The workspace its tools act on.
        prompt: How it tells a model to work, read once from ``prompt.md``.
        noting: What opens the repository's ``AGENTS.md`` in the instructions.
        skills: The skills it ships, read once from ``skills/``.
        found: The most lines glob and grep return.
    """

    requires: ClassVar[tuple[type, ...]] = (BaseWorkspace,)
    prompt: ClassVar[str] = Path(__file__).with_name("prompt.md").read_text().strip()
    noting: ClassVar[str] = "The repository's AGENTS.md says:"
    skills: ClassVar[list[Skill]] = [
        Skill.load(folder) for folder in sorted(Path(__file__).with_name("skills").iterdir())
    ]
    found: ClassVar[int] = 200

    async def apply(self, ctx: Context, config: CodingConfig) -> None:
        """Offer the tools, the skills and the instructions to every run in the kernel."""
        self.workspace = ctx.get(BaseWorkspace)
        reading = [Tool.of(function, None, True) for function in (self.read, self.glob, self.grep)]
        changing = [Tool.of(function, None) for function in (self.write, self.edit, self.run)]
        ctx.on(ListTools, ListTools.offering(*reading, *changing))
        ctx.on(ListSkills, ListSkills.offering(*self.skills))
        ctx.on(ListInstructions, self.instruct)

    async def instruct(
        self,
        event: ListInstructions,
        proceed: Callable[[ListInstructions], Awaitable[list[str]]],
    ) -> list[str]:
        """List the harness's prompt, then the workspace's AGENTS.md when it has one."""
        try:
            agents = (await self.workspace.read("AGENTS.md")).decode(errors="replace").strip()
        except FileNotFoundError:
            return [self.prompt, *await proceed(event)]
        return [self.prompt, f"{self.noting}\n\n{agents}", *await proceed(event)]

    async def read(
        self,
        path: Annotated[str, Field(description="The file's path.")],
        offset: Annotated[int, Field(description="The first line to read, counted from 1.")] = 1,
        limit: Annotated[int, Field(description="The most lines to read.")] = 2000,
    ) -> str:
        """Read a file, each line after its number. Read a long one in parts."""
        lines = (await self.workspace.read(path)).decode(errors="replace").splitlines()
        if not lines:
            return f"{path} is empty"
        shown = lines[offset - 1 : offset - 1 + limit]
        numbered = "\n".join(f"{offset + index:>6}\t{line}" for index, line in enumerate(shown))
        left = len(lines) - (offset - 1) - len(shown)
        return numbered + (f"\n({left} more lines)" if left > 0 else "")

    async def glob(
        self,
        pattern: Annotated[str, Field(description="A glob pattern, such as src/**/*.py.")],
    ) -> str:
        """List the files whose paths match a glob pattern, one a line."""
        Coding.inside(pattern)
        listing = "find . -name .git -prune -o -type f -print"
        ran = await self.workspace.execute(listing, self.config.timeout_seconds)
        paths = sorted(line.removeprefix("./") for line in ran.output.splitlines())
        matched = [path for path in paths if PurePosixPath(path).full_match(pattern)]
        return "\n".join(matched[: self.found]) or "No file matches"

    async def grep(
        self,
        pattern: Annotated[str, Field(description="An extended regular expression.")],
        path: Annotated[str, Field(description="The file or folder to search.")] = ".",
    ) -> str:
        """Search files for lines matching a regular expression: each with its file and number.

        Lines list file by file, in path order.
        """
        Coding.inside(path)
        searching = (
            f"grep -rnIE --exclude-dir=.git -e {shlex.quote(pattern)} -- {shlex.quote(path)} "
            f"| head -n {self.found}"
        )
        ran = await self.workspace.execute(searching, self.config.timeout_seconds)
        lines = sorted(ran.output.splitlines(), key=lambda line: line.split(":", 1)[0])
        return "\n".join(lines) or "No line matches"

    async def write(
        self,
        path: Annotated[str, Field(description="The file's path.")],
        content: Annotated[str, Field(description="All the file should hold.")],
    ) -> str:
        """Write a file whole, making it if it is new. Change part of a file with edit."""
        await self.workspace.write(path, content.encode())
        return f"Wrote {path}"

    async def edit(
        self,
        path: Annotated[str, Field(description="The file's path.")],
        old: Annotated[str, Field(description="The text to replace, exactly as the file has it.")],
        new: Annotated[str, Field(description="The text to put in its place.")],
        every: Annotated[bool, Field(description="Replace every time old appears.")] = False,
    ) -> str:
        """Replace text in a file. old must appear in it once, unless every is set."""
        text = (await self.workspace.read(path)).decode()
        count = text.count(old) if old else 0
        if count == 0:
            raise ValueError(f"{path} does not hold the text to replace")
        if count > 1 and not every:
            raise ValueError(
                f"{path} holds the text to replace {count} times: give more of it, or set every",
            )
        await self.workspace.write(path, text.replace(old, new).encode())
        return f"Edited {path}"

    async def run(
        self,
        command: Annotated[str, Field(description="A shell command.")],
    ) -> str:
        """Run a shell command at the repository's root, and read its exit code and output."""
        ran = await self.workspace.execute(command, self.config.timeout_seconds)
        output = Coding.cut(ran.output, self.config.output_chars)
        if ran.exit_code is None:
            return f"Stopped after {self.config.timeout_seconds:g} seconds\n{output}"
        return f"Exit code {ran.exit_code}\n{output}"

    @staticmethod
    def inside(path: str) -> None:
        """Refuse a path or pattern that leads outside the workspace.

        Raises:
            ValueError: It is absolute, or climbs out through ``..``.
        """
        given = PurePosixPath(path)
        if given.is_absolute() or ".." in given.parts:
            raise ValueError(f"{path} is outside the repository")

    @staticmethod
    def cut(text: str, limit: int) -> str:
        """Return ``text`` cut to ``limit`` characters: its first quarter and its last part."""
        if len(text) <= limit:
            return text
        head, tail = limit // 4, limit - limit // 4
        return f"{text[:head]}\n[{len(text) - limit} characters cut]\n{text[-tail:]}"
