"""Chunks: the pieces a streamed reply arrives in, folded by ``Message.absorb``."""

from typing import Any

from pydantic import BaseModel, Field

from ostro.messages.models.message import StopReason
from ostro.messages.models.part import Part
from ostro.messages.models.usage import Usage


class Chunk(BaseModel):
    """One piece of a streamed assistant message, applied by ``Message.absorb``."""

    index: int = Field(
        default=0, description="The position of the part this chunk starts or extends.",
    )
    part: Part | None = Field(
        default=None, description="A part starting at index, with whatever content it has so far.",
    )
    text: str = Field(
        default="",
        description="Appended to the part at index: a text or thinking part's text, or a tool "
        "call's arguments.",
    )
    provider_data: dict[str, dict[str, Any]] = Field(
        default_factory=dict, description="Merged into the provider data of the part at index.",
    )
    usage: Usage | None = Field(default=None, description="Usage so far; replaces the earlier.")
    stop: StopReason | None = Field(default=None, description="Why the model stopped.")
    model: str | None = Field(default=None, description="The model that wrote the message.")
