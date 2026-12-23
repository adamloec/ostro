"""The coding harness: tools an agent works in a repository with, and how it is told to work."""

import shlex
from collections.abc import Awaitable, Callable
from itertools import takewhile
from pathlib import Path, PurePosixPath
from typing import Annotated, ClassVar

from pydantic import Field, PrivateAttr

from ostro import BasePlugin, Context, ListInstructions, ListSkills, ListTools, Skill, Tool
from ostro.plugins.workspaces import BaseWorkspace


class Coding(BasePlugin):
    """A coding harness: tools that read, search, change and run what is in a workspace.

    Loaded beside a workspace, it gives every run in the kernel its tools, its skills, and its
    prompt ahead of the agent's own instructions, then the workspace's ``AGENTS.md`` when there is
    one. Every path is relative to the workspace's root, and glob and grep refuse one that leads
    outside it. read, glob and grep only read, so ``Approvals`` runs them in every mode. write,
    edit and run each run alone, so what a reply changes happens in the order the model sent it.

    Attributes:
        requires: The workspace its tools act on.
        prompt: How it tells a model to work, read once from ``prompt.md``.
        noting: What opens the repository's ``AGENTS.md`` in the instructions.
        skills: The skills it ships, read once from ``skills/``.
        found: The most lines glob and grep return.
        listing: The shell script that lists the files at ``$at``, a path from the workspace's
            root, in path order: the file itself, or all in a folder. git lists a folder it does
            not ignore, so what it ignores is left out, and ``find`` any other. ``find`` also
            drops what git lists but is gone, and goes into repositories inside the folder.
            Installed packages are left out, unless ``$at`` leads into them.
    """

    requires: ClassVar[tuple[type, ...]] = (BaseWorkspace,)
    prompt: ClassVar[str] = Path(__file__).with_name("prompt.md").read_text().strip()
    noting: ClassVar[str] = "The repository's AGENTS.md says:"
    skills: ClassVar[list[Skill]] = [
        Skill.load(folder) for folder in sorted(Path(__file__).with_name("skills").iterdir())
    ]
    found: ClassVar[int] = 200
    listing: ClassVar[str] = r"""
        if [ -d "$at" ]; then
            cd "$at" || exit
            git check-ignore -q . 2>/dev/null
            if [ $? -eq 1 ]; then
                git ls-files -zco --exclude-standard | tr '\0' '\n' |
                    sed -E 's|^|./|; /\/(node_modules|\.venv|__pycache__)\//d'
            else
                echo .
            fi | tr '\n' '\0' | xargs -0 -r sh -c '
                find "$@" \( -name .git -o -name node_modules -o -name .venv -o -name venv \
                    -o -name __pycache__ \) -prune -o -type f -print 2>/dev/null
            ' sh | LC_ALL=C sort -u |
                LC_ALL=C awk '{ print ENVIRON["at"] substr($0, 2) }'
        else
            printf '%s\n' "$at"
        fi
    """

    timeout_seconds: float = Field(
        default=300,
        description="How long a command may run before it is stopped.",
    )
    output_chars: int = Field(
        default=30_000,
        description="The most of a command's output the model reads: its start and its end, "
        "with how much was cut between them.",
    )

    _workspace: BaseWorkspace = PrivateAttr()

    async def apply(self, ctx: Context) -> None:
        """Offer the tools, the skills and the instructions to every run in the kernel."""
        self._workspace = ctx.get(BaseWorkspace)
        reading = [Tool.of(function, None, True) for function in (self.read, self.glob, self.grep)]
        changing = [
            Tool.of(self.write, None, runs_alone=True, acts_on="path", edits=True),
            Tool.of(self.edit, None, runs_alone=True, acts_on="path", edits=True),
            Tool.of(self.run, None, runs_alone=True, acts_on="command"),
        ]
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
            agents = (await self._workspace.read("AGENTS.md")).decode(errors="replace").strip()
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
        lines = (await self._workspace.read(path)).decode(errors="replace").splitlines()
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
        """List the files whose paths match a glob pattern, one a line, in path order.

        Files git ignores and installed packages are left out, unless pattern starts with their
        folder.
        """
        folders = PurePosixPath(pattern).parts[:-1]
        named = takewhile(lambda folder: not set("*?[") & set(folder), folders)
        paths = await self.search(str(PurePosixPath(*named)), "cat")
        matched = [path for path in paths if PurePosixPath(path).full_match(pattern)]
        return self.counted(matched[: self.found], len(matched)) or "No file matches"

    async def grep(
        self,
        pattern: Annotated[str, Field(description="An extended regular expression.")],
        path: Annotated[str, Field(description="The file or folder to search.")] = ".",
    ) -> str:
        """Search files for lines matching a regular expression: each with its file and number.

        Lines list file by file, in path order. Files git ignores and installed packages are left
        out, unless path leads to them.
        """
        *lines, total = await self.search(
            path,
            f"tr '\\n' '\\0' | xargs -0 -r grep -nHIE -e {shlex.quote(pattern)} -- 2>&1 "
            f"| LC_ALL=C awk 'NR <= {self.found}; END {{ print NR }}'",
        )
        return self.counted(lines, int(total)) or "No line matches"

    async def write(
        self,
        path: Annotated[str, Field(description="The file's path.")],
        content: Annotated[str, Field(description="All the file should hold.")],
    ) -> str:
        """Write a file whole, making it if it is new. Change part of a file with edit."""
        await self._workspace.write(path, content.encode())
        return f"Wrote {path}"

    async def edit(
        self,
        path: Annotated[str, Field(description="The file's path.")],
        old: Annotated[str, Field(description="The text to replace, exactly as the file has it.")],
        new: Annotated[str, Field(description="The text to put in its place.")],
        every: Annotated[bool, Field(description="Replace every time old appears.")] = False,
    ) -> str:
        """Replace text in a file. old must appear in it once, unless every is set."""
        text = (await self._workspace.read(path)).decode()
        count = text.count(old) if old else 0
        if count == 0:
            raise ValueError(f"{path} does not hold the text to replace")
        if count > 1 and not every:
            raise ValueError(
                f"{path} holds the text to replace {count} times: give more of it, or set every",
            )
        await self._workspace.write(path, text.replace(old, new).encode())
        return f"Edited {path}"

    async def run(
        self,
        command: Annotated[str, Field(description="A shell command.")],
    ) -> str:
        """Run a shell command at the repository's root, and read its exit code and output."""
        ran = await self._workspace.execute(command, self.timeout_seconds)
        output = Coding.cut(ran.output, self.output_chars)
        if ran.exit_code is None:
            return f"Stopped after {self.timeout_seconds:g} seconds\n{output}"
        return f"Exit code {ran.exit_code}\n{output}"

    async def search(self, path: str, command: str) -> list[str]:
        """Pipe the paths of the files at ``path`` into ``command``, and return its lines.

        Raises:
            ValueError: ``path`` leads outside the workspace.
            TimeoutError: The command ran past ``timeout_seconds``.
        """
        Coding.inside(path)
        at = shlex.quote(f"./{PurePosixPath(path)}".removesuffix("/."))
        ran = await self._workspace.execute(
            f"export at={at}\n{{ {self.listing} }} | {command}", self.timeout_seconds,
        )
        if ran.exit_code is None:
            raise TimeoutError(f"The search ran past {self.timeout_seconds:g} seconds")
        return [line.removeprefix("./") for line in ran.output.splitlines()]

    @classmethod
    def counted(cls, lines: list[str], total: int) -> str:
        """Return ``lines``, the first ``found`` of ``total``, then how many that leaves out."""
        left = total - cls.found
        more = [f"({left:,} more: narrow the search to see them)"] if left > 0 else []
        return "\n".join([*lines, *more])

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
