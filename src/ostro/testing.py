"""Testing — a provider that plays back replies you write, for driving agents without a model.

Give it the replies, run the agent, then read what the agent sent:

    provider = Scripted(replies=[calling(looking), answering("Paris is city_042.")])
    run = await Agent(provider=provider, tools=[city_id]).run("Find Paris.")
    first_request = provider.prompts[0]
"""

from collections.abc import AsyncGenerator, Callable

from pydantic import Field

from ostro.core.messages import (
    Chunk,
    Message,
    Part,
    Role,
    StopReason,
    Text,
    Thinking,
    ToolCall,
    Usage,
)
from ostro.core.prompt import Prompt
from ostro.core.provider import BaseProvider


class Scripted(BaseProvider):
    """Streams a reply you wrote for each request, each text in two pieces, and keeps them all.

    It sends nothing anywhere, so a test drives an agent, its tools and its plugins without a
    model or a recording.
    """

    name: str = Field(default="scripted", description="The provider's name, as errors report it.")
    model: str = Field(default="test", description="The model its replies say wrote them.")
    base_url: str = Field(
        default="http://scripted.test", description="An address it never sends to.",
    )
    replies: list[Message] = Field(
        default_factory=list, description="The replies to give, one for each request, in order.",
    )
    reply: Callable[[Prompt], Message] | None = Field(
        default=None,
        description="Writes each reply from its request, in place of ``replies``, for a test "
        "whose replies depend on what the agent sent.",
    )
    prompts: list[Prompt] = Field(
        default_factory=list, description="Every request it was sent, in order.",
    )

    async def stream(self, prompt: Prompt) -> AsyncGenerator[Chunk]:
        """Keep ``prompt``, then stream the next reply: a text or thinking part in two chunks.

        Raises:
            IndexError: It was sent more requests than it has ``replies``.
        """
        self.prompts.append(prompt)
        written = self.reply(prompt) if self.reply else self.replies[len(self.prompts) - 1]
        yield Chunk(model=self.model)
        for index, part in enumerate(written.parts):
            if isinstance(part, Text | Thinking):
                yield Chunk(index=index, part=part.model_copy(update={"text": part.text[:1]}))
                yield Chunk(index=index, text=part.text[1:])
            else:
                yield Chunk(index=index, part=part)
        yield Chunk(stop=written.stop, usage=written.usage)


def calling(*calls: ToolCall) -> Message:
    """Return a reply that makes ``calls``."""
    return Message(role=Role.ASSISTANT, parts=list(calls), stop=StopReason.TOOL_CALLS)


def answering(text: str, usage: Usage | None = None) -> Message:
    """Return a reply that answers with ``text``, and used ``usage`` when given."""
    parts: list[Part] = [Text(text=text)]
    return Message(role=Role.ASSISTANT, parts=parts, stop=StopReason.END_TURN, usage=usage)
