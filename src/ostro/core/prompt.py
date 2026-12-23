"""Prompts — everything a model is given for one reply: the settings it is asked with, and more."""

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from ostro.core.messages import Message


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
    reads_only: bool = Field(
        default=False,
        description="Whether the tool only reads, changing nothing. No provider sends it: it "
        "tells a review, such as Approvals, that a call can run in any mode.",
    )
    runs_alone: bool = Field(
        default=False,
        description="Whether each call runs with no other call of its reply, in the order the "
        "model sent them. No provider sends it: it tells the run.",
    )
    acts_on: str | None = Field(
        default=None,
        description="The argument that says what a call acts on, such as a file or a command. No "
        "provider sends it: it tells a review which calls are alike.",
    )
    edits: bool = Field(
        default=False,
        description="Whether a call changes the file it acts on, and nothing else. No provider "
        "sends it: it tells a review, such as Approvals in edit mode.",
    )


class Settings(BaseModel):
    """How a model is asked for each reply. A provider leaves out what its API refuses."""

    max_tokens: int | None = Field(
        default=None,
        description="The most tokens a reply may use. None lets the provider decide; "
        "Anthropic, which needs a value, then uses 64,000.",
    )
    effort: Effort | None = Field(
        default=None,
        description="How hard the model works. OpenAI's Chat Completions refuses it in a request "
        "with tools, and its provider leaves it out there.",
    )
    temperature: float | None = Field(
        default=None,
        description="How freely the model samples: lower is more predictable. Anthropic's API "
        "takes none, and its provider leaves it out.",
    )
    top_p: float | None = Field(
        default=None,
        description="The share of the likeliest tokens the model samples from. Anthropic's API "
        "takes none, and its provider leaves it out.",
    )
    show_thinking: bool = Field(
        default=False, description="Ask for readable thinking where the provider hides it.",
    )
    stop_sequences: list[str] = Field(
        default_factory=list, description="Text that ends a reply when the model writes it.",
    )
    cache: bool = Field(
        default=True,
        description="Cache each request's prompt, so the next request reads what it repeats "
        "from the cache at a lower price. On by default: measured on Claude Haiku 5.5, it cut "
        "a tool-using run's cost by half to three quarters, at the same speed and accuracy. "
        "Anthropic caches only when asked; OpenAI caches on its own.",
    )


class Prompt(Settings):
    """Everything a model is given for one reply: the transcript, the tools and the settings."""

    messages: list[Message] = Field(description="The transcript so far, oldest first.")
    tools: list[ToolSpec] = Field(default_factory=list, description="Tools the model may call.")
    use_tools: bool = Field(
        default=True,
        description="Whether the model may call the tools in this reply. It still sees them, "
        "since the transcript may hold calls to them.",
    )
    output: dict[str, Any] | None = Field(
        default=None,
        description="The JSON schema a final answer must match, for providers that constrain "
        "it. None leaves the answer free text.",
    )
    summarize: bool = Field(
        default=False,
        description="Ask the provider to sum up the conversation instead of replying to it: "
        "the reply is one Compaction part. Only a provider that compacts takes it.",
    )
    headers: dict[str, str] = Field(
        default_factory=dict,
        description="HTTP headers sent with the request, such as a trace's traceparent. The "
        "provider's own, its key among them, take precedence.",
    )
