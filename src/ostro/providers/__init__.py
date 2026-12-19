"""Providers: adapters that stream a prompt to a model API and its reply back as chunks."""

from ostro.providers.anthropic import AnthropicPlugin, AnthropicProvider
from ostro.providers.base import BaseProvider
from ostro.providers.models.prompt import Effort, Prompt, ToolSpec
from ostro.providers.models.provider_for import ProviderFor
from ostro.providers.openai import OpenAIPlugin, OpenAIProvider
from ostro.providers.plugin import ProviderPlugin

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
