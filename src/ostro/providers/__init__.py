"""Providers: adapters that stream a prompt to a model API and its reply back as chunks."""

from ostro.providers.anthropic import AnthropicPlugin, AnthropicProvider
from ostro.providers.base import BaseProvider, ProviderFor
from ostro.providers.models import AnthropicConfig, Effort, OpenAIConfig, Prompt, ToolSpec
from ostro.providers.openai import OpenAIPlugin, OpenAIProvider

__all__ = [
    "AnthropicConfig",
    "AnthropicPlugin",
    "AnthropicProvider",
    "BaseProvider",
    "Effort",
    "OpenAIConfig",
    "OpenAIPlugin",
    "OpenAIProvider",
    "Prompt",
    "ProviderFor",
    "ToolSpec",
]
