"""Provider models: what a model is given for one reply, and how to reach each provider."""

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, SecretStr

from ostro.messages import Message


class Effort(StrEnum):
    """How hard a model works on a reply, for providers that take an effort level."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    XHIGH = "xhigh"
    MAX = "max"


class ToolSpec(BaseModel):
    """A tool as a model sees it: its name, what it does and its parameters."""

    name: str = Field(description="The tool's name, unique within one prompt.")
    description: str = Field(default="", description="What the tool does, for the model.")
    parameters: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}},
        description="The JSON schema of the tool's arguments.",
    )


class Prompt(BaseModel):
    """Everything a model is given for one reply."""

    model: str = Field(description="The provider's own model id, without the provider prefix.")
    messages: list[Message] = Field(description="The transcript so far, oldest first.")
    tools: list[ToolSpec] = Field(default_factory=list, description="Tools the model may call.")
    max_tokens: int | None = Field(
        default=None,
        description="The most tokens the reply may use. None lets the provider decide; "
        "Anthropic, which needs a value, then uses 64,000.",
    )
    effort: Effort | None = Field(default=None, description="How hard the model works.")
    show_thinking: bool = Field(
        default=False, description="Ask for readable thinking where the provider hides it.",
    )
    stop_sequences: list[str] = Field(
        default_factory=list, description="Text that ends the reply when the model writes it.",
    )


class AnthropicConfig(BaseModel):
    """How to reach the Anthropic Messages API."""

    name: str = Field(default="anthropic", description="The provider name it answers for.")
    api_key: SecretStr = Field(description="The API key. Required, so a missing key fails.")
    base_url: str = Field(default="https://api.anthropic.com", description="The API's address.")
    timeout_seconds: float = Field(default=600, description="How long one request may take.")


class OpenAIConfig(BaseModel):
    """How to reach an OpenAI-compatible Chat Completions API."""

    name: str = Field(default="openai", description="The provider name it answers for.")
    api_key: SecretStr = Field(
        default=SecretStr(""),
        description="Sent as a bearer token when set. Local servers such as Ollama need none.",
    )
    base_url: str = Field(
        default="https://api.openai.com/v1",
        description="The API's address, such as http://localhost:11434/v1 for Ollama.",
    )
    timeout_seconds: float = Field(default=600, description="How long one request may take.")
