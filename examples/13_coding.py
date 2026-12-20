"""Coding: an agent fixes a failing test in a repository, through the coding harness.

    ANTHROPIC_API_KEY=... uv run examples/13_coding.py

Name a workspace and then ``Coding`` among the agent's plugins, and each run can read, search,
edit and run what is in the repository. It gets the harness's prompt, then what the repository's
``AGENTS.md`` says, ahead of the agent's own instructions, and the harness's skills. This one
makes a small repository with a failing test in a temporary folder, asks the agent to fix it,
and prints each tool call as the model makes it. ``Approvals`` in read mode would let it read
but not change anything.
"""

import asyncio
import os
import tempfile
from pathlib import Path

from ostro import Agent
from ostro.messages import ToolCall
from ostro.plugins.workspaces import LocalWorkspace
from ostro.providers import Anthropic
from ostro_coding import Coding


def repository(root: Path) -> None:
    """Write a repository whose test fails: the discount is applied the wrong way round."""
    (root / "prices.py").write_text(
        "def total(prices: list[float], discount: float) -> float:\n"
        '    """Return the sum of the prices, less the discount: 0.25 takes a quarter off."""\n'
        "    return sum(prices) * discount\n",
    )
    (root / "test_prices.py").write_text(
        "from prices import total\n\n"
        "assert total([10, 30], 0.25) == 30, total([10, 30], 0.25)\n"
        'print("ok")\n',
    )
    (root / "AGENTS.md").write_text("Run the tests with: python3 test_prices.py\n")


async def main() -> None:
    """Make the repository, let the agent fix it, and show what it changed."""
    with tempfile.TemporaryDirectory() as folder:
        repository(Path(folder))
        agent = Agent(
            name="coder",
            provider=Anthropic(model="claude-opus-5-5", api_key=os.environ["ANTHROPIC_API_KEY"]),
            plugins=[LocalWorkspace(root=Path(folder)), Coding()],
        )
        run = agent.stream("The test fails. Fix the bug.")
        async for part in run:
            if isinstance(part, ToolCall):
                print(f"{part.name} {part.arguments}")
        print(f"\n{run.text}\n\n{(Path(folder) / 'prices.py').read_text()}")


if __name__ == "__main__":
    asyncio.run(main())
