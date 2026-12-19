"""Message parts: text, files, tool calls and results, and thinking."""

from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

type Part = Annotated[Text | File | ToolCall | ToolResult | Thinking, Field(discriminator="kind")]
"""Any part of a message, told apart by its ``kind``."""


class BasePart(BaseModel):
    """Base for every part of a message."""

    provider_data: dict[str, dict[str, Any]] = Field(
        default_factory=dict,
        description="Opaque data a provider needs back on a later request, such as a thinking "
        "signature, keyed by provider name. Other providers ignore it.",
    )


class Text(BasePart):
    """Plain text."""

    kind: Literal["text"] = "text"
    text: str = Field(default="", description="The text.")


class File(BasePart):
    """A file given inline or by URL: an image, a PDF, audio or anything else."""

    model_config = ConfigDict(ser_json_bytes="base64", val_json_bytes="base64")

    kind: Literal["file"] = "file"
    media_type: str = Field(description="The file's media type, such as ``image/png``.")
    data: bytes | None = Field(
        default=None, description="The file's bytes, base64 in JSON. Exactly one of this or url.",
    )
    url: str | None = Field(
        default=None, description="Where the file is. Exactly one of this or data.",
    )
    name: str | None = Field(default=None, description="The file's name, when it has one.")

    @model_validator(mode="after")
    def has_one_source(self) -> Self:
        """Refuse a file with both inline data and a URL, or with neither."""
        if (self.data is None) == (self.url is None):
            raise ValueError("A file needs exactly one of data or url")
        return self


class ToolCall(BasePart):
    """A model asking for a tool to run."""

    kind: Literal["tool_call"] = "tool_call"
    id: str = Field(description="Identifies the call; its result answers with the same id.")
    name: str = Field(description="The tool's name.")
    arguments: str = Field(
        default="",
        description="The arguments as the JSON text the model wrote. The tool validates it "
        "against its parameters.",
    )


class ToolResult(BasePart):
    """What a tool returned for one call."""

    kind: Literal["tool_result"] = "tool_result"
    call_id: str = Field(description="The id of the call this answers.")
    content: list[Annotated[Text | File, Field(discriminator="kind")]] = Field(
        default_factory=list, description="What the tool returned.",
    )
    is_error: bool = Field(default=False, description="Whether the tool failed.")


class Thinking(BasePart):
    """A model's reasoning before its answer."""

    kind: Literal["thinking"] = "thinking"
    text: str = Field(
        default="",
        description="The reasoning, or empty when the provider returns it only in an opaque "
        "form kept in provider_data.",
    )
