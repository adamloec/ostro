"""Skills: instructions a model reads only when a task calls for them.

    ANTHROPIC_API_KEY=... uv run examples/09_skills.py

A skill is a folder with a ``SKILL.md`` whose frontmatter names it and says when to use it. The
agent lists each skill's name and description in its instructions, and gives the model a
``skill`` tool that reads the skill, and any other file in its folder, when it needs to. Long
instructions cost nothing until they are used.
"""

import asyncio
import os
from pathlib import Path

from ostro import Agent, Skill
from ostro.providers import Anthropic


async def main() -> None:
    """Ask for release notes, which the release-notes skill says how to write."""
    agent = Agent(
        provider=Anthropic(model="claude-opus-5-5", api_key=os.environ["ANTHROPIC_API_KEY"]),
        skills=[Skill.load(Path(__file__).parent / "skills" / "release-notes")],
    )

    run = await agent.run(
        "Release notes for 2.4.0: CSV export added; login page loads twice as fast; the "
        "crash when a name held an emoji is gone; dark mode now follows the system setting.",
    )

    print(run.text)


if __name__ == "__main__":
    asyncio.run(main())
