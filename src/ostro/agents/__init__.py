"""Outside agents: programs with a loop, tools and sign-in of their own, such as Claude Code.

``base`` holds what each fills in; ``claude_code`` is Claude Code. So far each has its account:
who it is signed in as, and what its usage is billed to.
"""

from ostro.agents.base import BaseAccount, SignIn
from ostro.agents.claude_code import ClaudeCodeAccount

__all__ = ["BaseAccount", "ClaudeCodeAccount", "SignIn"]
