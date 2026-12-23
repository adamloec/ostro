"""Messages — the one format every provider adapter translates to and from.

A transcript is a list of ``Message``. Each message holds typed parts; anything one provider
needs back on a later request, such as a thinking signature, rides along on its part in
``provider_data``, keyed by provider. A streamed reply arrives as ``Chunk`` objects that
``Message.absorb`` folds, in order, into the same message a complete reply would be.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

type Part = Annotated[
    Text | File | ToolCall | ToolResult | Thinking | Compaction, Field(discriminator="kind"),
]
"""Any part of a message, told apart by its ``kind``."""

type Content = str | Sequence[Text | File]
"""What a user asks or a tool returns: text, or text and files in the order they are read."""


class Role(StrEnum):
    """Who a message is from."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class StopReason(StrEnum):
    """Why a model stopped writing."""

    END_TURN = "end_turn"
    TOOL_CALLS = "tool_calls"
    MAX_TOKENS = "max_tokens"
    STOP_SEQUENCE = "stop_sequence"
    REFUSAL = "refusal"
    STOPPED = "stopped"
    """The run was stopped while the reply was being written: it holds the text it had."""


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
    """A file given inline or by URL, such as an image, a PDF or a CSV.

    A model is shown an image or a PDF as it is, and an inline text file as text. The provider
    fetches a URL itself, so it must be one the provider can reach, for as long as the
    conversation is sent, unless the agent's ``load_file`` finds the file by it. OpenAI's Chat
    Completions takes a URL for images alone.
    """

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

    @property
    def written(self) -> str | None:
        """What an inline text file says, after its name, or None for any other file.

        Providers differ in the text files they take, and every model reads text.
        """
        kind = self.media_type
        if self.data is None or not (kind.startswith("text/") or kind.endswith(("json", "xml"))):
            return None
        return f"{self.name or 'file'}:\n\n{self.data.decode(errors='replace')}"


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
    data: Any = Field(
        default=None,
        description="What the tool gave the application beside its content, as JSON, such as the "
        "rows of a table. No model is sent it.",
    )


class Thinking(BasePart):
    """A model's reasoning before its answer."""

    kind: Literal["thinking"] = "thinking"
    text: str = Field(
        default="",
        description="The reasoning, or empty when the provider returns it only in an opaque "
        "form kept in provider_data.",
    )


class Compaction(BasePart):
    """A summary of the conversation before it, which the message that holds it opens with.

    Later requests start from it. One a provider wrote itself keeps in ``provider_data`` what
    that provider needs to take it back as its own; any other provider reads its text.
    """

    kind: Literal["compaction"] = "compaction"
    text: str = Field(description="The summary, as the model reads it.")


class Usage(BaseModel):
    """Tokens one model reply used, and what they cost."""

    input_tokens: int = Field(default=0, description="Prompt tokens read at the full rate.")
    output_tokens: int = Field(default=0, description="Tokens written, thinking included.")
    cache_read_tokens: int = Field(default=0, description="Prompt tokens read from the cache.")
    cache_write_tokens: int = Field(default=0, description="Prompt tokens written to the cache.")
    cost_usd: float | None = Field(
        default=None,
        description="What the tokens cost, in US dollars. None when the model's price is unknown.",
    )

    @property
    def total(self) -> int:
        """Every token counted, read or written, cached or not."""
        return (
            self.input_tokens + self.output_tokens + self.cache_read_tokens
            + self.cache_write_tokens
        )

    @property
    def prompt(self) -> int:
        """Every token read, cached or not."""
        return self.total - self.output_tokens

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
            cost_usd=(
                None
                if self.cost_usd is None and other.cost_usd is None
                else (self.cost_usd or 0) + (other.cost_usd or 0)
            ),
        )

    def beyond(self, other: Usage) -> Usage:
        """Return what this has over ``other``, each count on its own and none below zero."""
        counts = {
            name: max(0, (getattr(self, name) or 0) - (getattr(other, name) or 0))
            for name in Usage.model_fields
        }
        return Usage(**counts)


@dataclass(frozen=True, slots=True, kw_only=True)
class Chunk:
    """One piece of a streamed assistant message, applied by ``Message.absorb``.

    A plain record rather than a validated model: a provider makes one for every streamed piece
    from what its API sent, and nothing keeps it once it is absorbed.

    Attributes:
        index: The position of the part this chunk starts or extends.
        part: A part starting at index, with whatever content it has so far.
        text: Appended to the part at index: a text or thinking part's text, or a tool call's
            arguments.
        provider_data: Merged into the provider data of the part at index.
        usage: Usage so far; replaces the earlier.
        beside: What was used besides the reply so far; replaces the earlier.
        stop: Why the model stopped.
        model: The model that wrote the message.
        title: What the conversation is called now, from what gives it a title.
    """

    index: int = 0
    part: Part | None = None
    text: str = ""
    provider_data: dict[str, dict[str, Any]] = field(default_factory=dict)
    usage: Usage | None = None
    beside: Usage | None = None
    stop: StopReason | None = None
    model: str | None = None
    title: str | None = None


class Message(BaseModel):
    """One message of a transcript.

    The usage, stop, model and title fields are set on an assistant message a model wrote, and
    usage on a summary too, for the reply that wrote it.
    """

    role: Role = Field(description="Who the message is from.")
    parts: list[Part] = Field(default_factory=list, description="The content, in order.")
    cache_point: bool = Field(
        default=False,
        description="Cache the prompt up to and including this message, for providers that cache.",
    )
    usage: Usage | None = Field(default=None, description="Tokens the reply used.")
    beside: Usage | None = Field(
        default=None,
        description="Tokens used besides the run's own replies since the message before, and "
        "what they cost: by the agents among its tools, or by a program with a loop of its own, "
        "such as for its subagents.",
    )
    stop: StopReason | None = Field(default=None, description="Why the model stopped.")
    model: str | None = Field(default=None, description="The model that wrote the reply.")
    title: str | None = Field(
        default=None,
        description="What the conversation was called when the reply was done, when something "
        "gives it a title, such as Claude Code.",
    )
    summary: bool = Field(
        default=False,
        description="This message sums up everything before it, so prompts start from the "
        "latest summary and leave out what it covers.",
    )
    starts_run: bool = Field(
        default=False,
        description="This message is the prompt a run started from, or was sent to one too late "
        "for it to answer. A run resumed with no prompt counts its turns and spending from the "
        "latest one.",
    )
    automatic: bool = Field(
        default=False,
        description="The run wrote this message, such as to say that an answer does not fit, and "
        "not the user, whose own messages a summary puts back.",
    )

    @property
    def spent(self) -> Usage:
        """What the message took in all: the reply it is, and what was used beside it."""
        return sum((used for used in (self.usage, self.beside) if used), Usage())

    @property
    def links(self) -> dict[str, File]:
        """The files it holds by URL, and those its tool results do, each by its URL."""
        held = [
            item
            for part in self.parts
            for item in (part.content if isinstance(part, ToolResult) else [part])
        ]
        return {item.url: item for item in held if isinstance(item, File) and item.url}

    def loaded(self, files: Mapping[str, Text | File]) -> Message:
        """Return a copy with ``files`` in place of what it and its results hold by URL."""
        parts: list[Part] = []
        for part in self.parts:
            if isinstance(part, ToolResult):
                content = [
                    files[item.url] if isinstance(item, File) and item.url else item
                    for item in part.content
                ]
                parts.append(part.model_copy(update={"content": content}))
            else:
                parts.append(files[part.url] if isinstance(part, File) and part.url else part)
        return self.model_copy(update={"parts": parts})

    @staticmethod
    def parted(content: Content) -> list[Text | File]:
        """Return ``content`` as the parts of a message: text alone is one part."""
        return [Text(text=content)] if isinstance(content, str) else list(content)

    @property
    def text(self) -> str:
        """The text of its text parts, joined."""
        return "".join(part.text for part in self.parts if isinstance(part, Text))

    def cut_short(self) -> None:
        """Make this a reply its run was stopped in, in place: only its text stays.

        A model takes back neither thinking nor a tool call that broke off, and a call that was
        whole was never run.
        """
        self.parts = [Text(text=self.text)]
        self.stop = StopReason.STOPPED

    def chunks(self) -> list[Chunk]:
        """Return chunks that ``absorb`` folds into a copy of this message: each part whole."""
        starts = [Chunk(index=index, part=part) for index, part in enumerate(self.parts)]
        return [*starts, Chunk(
            usage=self.usage, beside=self.beside, stop=self.stop, model=self.model,
            title=self.title,
        )]

    def added(self, chunk: Chunk) -> Text | Thinking | None:
        """Return the text or thinking an absorbed chunk added, as a part of its own.

        It holds what the chunk started its part with and the text it appended, so a reply can
        be shown as it is written. None for a chunk that added no text or thinking.
        """
        opened = chunk.part.text if isinstance(chunk.part, Text | Thinking) else ""
        if not opened and not chunk.text:
            return None
        part = self.parts[chunk.index]
        return type(part)(text=opened + chunk.text) if isinstance(part, Text | Thinking) else None

    def absorb(self, chunk: Chunk) -> None:
        """Apply one streamed chunk to this message, in place.

        A part in the chunk starts at its index; text and provider data join the part at that
        index; usage, stop reason, model and title replace what was there. Folding a stream's
        chunks in order gives the same message as the complete reply.

        Raises:
            ValueError: The chunk adds text to a part that holds none.
        """
        if chunk.part is not None:
            self.parts.insert(chunk.index, chunk.part.model_copy(deep=True))
        if chunk.text or chunk.provider_data:
            part = self.parts[chunk.index]
            match part:
                case ToolCall():
                    part.arguments += chunk.text
                case Text() | Thinking():
                    part.text += chunk.text
                case _ if chunk.text:
                    raise ValueError(f"A {part.kind} part takes no streamed text")
            for provider, data in chunk.provider_data.items():
                part.provider_data.setdefault(provider, {}).update(data)
        if chunk.usage is not None:
            self.usage = chunk.usage
        if chunk.beside is not None:
            self.beside = chunk.beside
        if chunk.stop is not None:
            self.stop = chunk.stop
        if chunk.model:
            self.model = chunk.model
        if chunk.title:
            self.title = chunk.title
