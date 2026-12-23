"""Providers: what powers an agent, each behind the same base.

A model API's provider streams a prompt to it, and its reply back as chunks. Claude Code is a
program with a loop, tools and sign-in of its own, and has its own package.
"""

from ostro.core.program import BaseProgram
from ostro.core.prompt import Effort, Prompt, Settings, ToolSpec
from ostro.core.provider import BaseProvider, Capability, ModelInfo, Price
from ostro.providers.account import BaseAccount, SignIn
from ostro.providers.anthropic import Anthropic, AnthropicModel
from ostro.providers.api import BaseAPI, Embeddings
from ostro.providers.claude_code import ClaudeCode, ClaudeCodeAccount
from ostro.providers.openai import OpenAI, OpenAIModel
from ostro.providers.openai_chat import OpenAIChat

__all__ = [
    "Anthropic",
    "AnthropicModel",
    "BaseAPI",
    "BaseAccount",
    "BaseProgram",
    "BaseProvider",
    "Capability",
    "ClaudeCode",
    "ClaudeCodeAccount",
    "Effort",
    "Embeddings",
    "ModelInfo",
    "OpenAI",
    "OpenAIChat",
    "OpenAIModel",
    "Price",
    "Prompt",
    "Settings",
    "SignIn",
    "ToolSpec",
]
