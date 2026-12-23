"""Outside agents: programs with a loop, tools and sign-in of their own, such as Claude Code.

Each is an ``Agent``, run like any other: a kernel's plugins see its replies and tool calls.
``base`` holds what an account fills in, and each program has its own package.
"""

from ostro.agents.base import BaseAccount, SignIn
from ostro.agents.claude_code import ClaudeCode, ClaudeCodeAccount

__all__ = ["BaseAccount", "ClaudeCode", "ClaudeCodeAccount", "SignIn"]
