"""Skills — folders of instructions and files an agent reads when a task calls for them.

A skill is a folder with a ``SKILL.md`` whose frontmatter names and describes it:

    ---
    name: pdf-forms
    description: Fill in PDF forms. Use when the user asks to complete a form.
    ---
    How to fill a form, step by step...

An agent lists its skills' names and descriptions in its instructions, and reads a skill, or
any file in its folder, through the ``skill`` tool only when it needs to.
"""

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field

from ostro.kernel import Listing
from ostro.tools import Tool


class SkillFile(BaseModel):
    """What the ``skill`` tool is asked for: a skill, and one file in its folder."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="The skill's name.")
    file: str = Field(
        default="SKILL.md",
        description="A file in the skill's folder, which its SKILL.md may point to.",
    )


class Skill(BaseModel):
    """A skill: what it is called, when to use it, and the folder that holds it."""

    name: str = Field(description="The name the model asks for it by.")
    description: str = Field(description="What it does and when to use it, for the model.")
    directory: Path = Field(description="The folder holding its SKILL.md and other files.")

    @classmethod
    def load(cls, directory: Path | str) -> Self:
        """Read a skill from its folder's ``SKILL.md``.

        The frontmatter between the ``---`` lines holds ``name`` and ``description``, one
        ``key: value`` line each; other keys are ignored.

        Raises:
            ValueError: The file does not open with frontmatter.
            ValidationError: The frontmatter lacks a name or a description.
        """
        folder = Path(directory)
        text = (folder / "SKILL.md").read_text()
        head, closed, _ = text.removeprefix("---\n").partition("\n---")
        if not text.startswith("---\n") or not closed:
            raise ValueError(f"{folder / 'SKILL.md'} does not open with --- frontmatter")
        lines = (line.partition(":") for line in head.splitlines())
        fields = {key.strip(): value.strip().strip("'\"") for key, _, value in lines if value}
        return cls.model_validate({**fields, "directory": folder})

    @staticmethod
    def catalog(skills: Sequence[Skill]) -> str:
        """Return the instructions that tell a model which skills it has: none when it has none."""
        if not skills:
            return ""
        listed = "\n".join(f"- {skill.name}: {skill.description}" for skill in skills)
        return (
            "You have these skills. Before a task one of them covers, read it with the skill "
            f"tool and follow it.\n{listed}"
        )

    @staticmethod
    def tool(skills: Sequence[Skill]) -> Tool:
        """Return the ``skill`` tool, which reads ``skills`` and the files in their folders."""
        description = "Read a skill's instructions, or another file in its folder."
        return Tool("skill", description, SkillFile, partial(Skill.read, skills), reads_only=True)

    @staticmethod
    async def read(skills: Sequence[Skill], name: str, file: str = "SKILL.md") -> str:
        """Return a file of the skill called ``name``.

        Raises:
            ValueError: No skill has that name, or the file lies outside the skill's folder.
        """
        skill = next((skill for skill in skills if skill.name == name), None)
        if skill is None:
            raise ValueError(f"No skill is named {name}")
        folder = skill.directory.resolve()
        path = (folder / file).resolve()
        if not path.is_relative_to(folder):
            raise ValueError(f"{file} is outside the {name} skill")
        return await asyncio.to_thread(path.read_text)


@dataclass(frozen=True)
class ListSkills(Listing[Skill]):
    """Asks for every skill a run may read: a plugin offers its skills by wrapping it."""
