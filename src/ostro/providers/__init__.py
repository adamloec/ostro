"""Providers: what powers an agent, each behind the same base.

A model API's provider streams a prompt to it, and its reply back as chunks. Claude Code is a
program with a loop, tools and sign-in of its own, and has its own package. So has vLLM, which
runs open models on this machine.
"""

from ostro.core.account import BaseAccount, SignIn
from ostro.core.program import BaseProgram
from ostro.core.prompt import Effort, Prompt, Settings, ToolSpec
from ostro.core.provider import BaseProvider, Capability, ListedModel, ModelInfo, Price
from ostro.providers.apis import (
    Anthropic,
    AnthropicModel,
    BaseAPI,
    Embeddings,
    OpenAI,
    OpenAIChat,
    OpenAIModel,
)
from ostro.providers.claude_code import ClaudeCode, ClaudeCodeAccount
from ostro.providers.vllm import VLLM, OpenModel, Progress

__all__ = [
    "VLLM",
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
    "ListedModel",
    "ModelInfo",
    "OpenAI",
    "OpenAIChat",
    "OpenAIModel",
    "OpenModel",
    "Price",
    "Progress",
    "Prompt",
    "Settings",
    "SignIn",
    "ToolSpec",
]
