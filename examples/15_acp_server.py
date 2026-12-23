"""Serving an agent over ACP, to an editor or another app that runs agents.

    ANTHROPIC_API_KEY=... uv run examples/15_acp_server.py

The app starts this program itself, so add it to the app rather than running it by hand. In Zed,
that is an entry in the settings:

    "agent_servers": {
      "ostro": {
        "type": "custom",
        "command": "uv",
        "args": ["run", "--project", "/path/to/ostro", "/path/to/ostro/examples/15_acp_server.py"],
        "env": {"ANTHROPIC_API_KEY": "..."}
      }
    }

Each conversation gets the coding harness in the folder the app has open. The app's user is asked
before anything is changed, and conversations are kept in ``~/.ostro/sessions``.
"""

import asyncio
import os
from collections.abc import Sequence
from pathlib import Path

from ostro import Agent, BasePlugin
from ostro.plugins.tools import Approvals
from ostro.plugins.workspaces import LocalWorkspace
from ostro.protocols.acp import ACPServer, ACPSession
from ostro.providers import Anthropic
from ostro.storage import FileStore
from ostro_coding import Coding


def coder(root: Path) -> Agent:
    """Return the agent of a conversation about the project in ``root``."""
    return Agent(
        name="coder",
        provider=Anthropic(model="claude-opus-5-5", api_key=os.environ["ANTHROPIC_API_KEY"]),
        store=FileStore(directory=Path.home() / ".ostro" / "sessions"),
    )


def plugins(root: Path) -> Sequence[BasePlugin]:
    """Return what the agent works with there: the project, and its user's approval."""
    return [LocalWorkspace(root=root), Coding(), Approvals(review=ACPSession.review)]


if __name__ == "__main__":
    asyncio.run(ACPServer(agent=coder, plugins=plugins).serve())
