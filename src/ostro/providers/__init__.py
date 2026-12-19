"""Providers: adapters that stream a prompt to a model API and its reply back as chunks."""

from ostro.providers.anthropic import AnthropicPlugin, AnthropicProvider
from ostro.providers.base import BaseProvider, ProviderFor, ProviderPlugin
from ostro.providers.models import Effort, Prompt, ToolSpec
from ostro.providers.openai import OpenAIPlugin, OpenAIProvider

__all__ = [
    "AnthropicPlugin",
    "AnthropicProvider",
    "BaseProvider",
    "Effort",
    "OpenAIPlugin",
    "OpenAIProvider",
    "Prompt",
    "ProviderFor",
    "ProviderPlugin",
    "ToolSpec",
]
