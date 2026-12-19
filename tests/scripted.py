"""A provider that streams prepared replies, and the replies, for driving agents without a model."""

from collections.abc import AsyncGenerator

from pydantic import Field

from ostro.messages import Chunk, Message, Part, Role, StopReason, Text, Thinking, ToolCall, Usage
from ostro.providers import BaseProvider, Prompt


class Scripted(BaseProvider):
    """Streams one prepared reply per prompt, each text in two pieces, and keeps every prompt."""

    name: str = "scripted"
    model: str = "test"
    base_url: str = "http://scripted.test"
    replies: list[Message] = Field(default_factory=list)
    prompts: list[Prompt] = Field(default_factory=list)

    async def stream(self, prompt: Prompt) -> AsyncGenerator[Chunk]:
        self.prompts.append(prompt)
        reply = self.replies[len(self.prompts) - 1]
        yield Chunk(model="scripted")
        for index, part in enumerate(reply.parts):
            if isinstance(part, Text | Thinking):
                yield Chunk(index=index, part=part.model_copy(update={"text": part.text[:1]}))
                yield Chunk(index=index, text=part.text[1:])
            else:
                yield Chunk(index=index, part=part)
        yield Chunk(stop=reply.stop, usage=reply.usage)


def calling(*calls: ToolCall) -> Message:
    """A reply that makes ``calls``."""
    return Message(role=Role.ASSISTANT, parts=list(calls), stop=StopReason.TOOL_CALLS)


def answering(text: str, usage: Usage | None = None) -> Message:
    """A reply that answers with ``text``."""
    parts: list[Part] = [Text(text=text)]
    return Message(role=Role.ASSISTANT, parts=parts, stop=StopReason.END_TURN, usage=usage)
