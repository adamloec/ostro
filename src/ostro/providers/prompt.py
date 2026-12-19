"""Prompts — everything a model is given for one reply, its tools and its effort level."""

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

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

    messages: list[Message] = Field(description="The transcript so far, oldest first.")
    tools: list[ToolSpec] = Field(default_factory=list, description="Tools the model may call.")
    max_tokens: int | None = Field(
        default=None,
        description="The most tokens the reply may use. None lets the provider decide; "
        "Anthropic, which needs a value, then uses 64,000.",
    )
    effort: Effort | None = Field(default=None, description="How hard the model works.")
    output: dict[str, Any] | None = Field(
        default=None,
        description="The JSON schema a final answer must match, for providers that constrain "
        "it. None leaves the answer free text.",
    )
    show_thinking: bool = Field(
        default=False, description="Ask for readable thinking where the provider hides it.",
    )
    stop_sequences: list[str] = Field(
        default_factory=list, description="Text that ends the reply when the model writes it.",
    )
