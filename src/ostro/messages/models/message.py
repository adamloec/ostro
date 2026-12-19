"""Messages: who a message is from, why a model stopped, and the message itself."""

from enum import StrEnum
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from ostro.messages.models.part import Part, Text, Thinking, ToolCall
from ostro.messages.models.usage import Usage

if TYPE_CHECKING:
    from ostro.messages.models.chunk import Chunk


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


class Message(BaseModel):
    """One message of a transcript.

    The usage, stop and model fields are set on an assistant message a model wrote.
    """

    role: Role = Field(description="Who the message is from.")
    parts: list[Part] = Field(default_factory=list, description="The content, in order.")
    cache_point: bool = Field(
        default=False,
        description="Cache the prompt up to and including this message, for providers that cache.",
    )
    usage: Usage | None = Field(default=None, description="Tokens the reply used.")
    stop: StopReason | None = Field(default=None, description="Why the model stopped.")
    model: str | None = Field(default=None, description="The model that wrote the reply.")

    def absorb(self, chunk: Chunk) -> None:
        """Apply one streamed chunk to this message, in place.

        A part in the chunk starts at its index; text and provider data join the part at that
        index; usage, stop reason and model replace what was there. Folding a stream's chunks
        in order gives the same message as the complete reply.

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
        self.usage = chunk.usage or self.usage
        self.stop = chunk.stop or self.stop
        self.model = chunk.model or self.model
