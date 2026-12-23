"""Inherited history — the model is told when earlier replies came from other models."""

from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import ClassVar

from ostro.core.events import StreamReply
from ostro.core.kernel import BasePlugin, Context
from ostro.core.messages import Message, Role, Text


class InheritedHistory(BasePlugin):
    """Tells the model, while the transcript holds replies other models wrote, to treat them so.

    A conversation can change models along the way. Each request whose transcript holds a reply
    from a model other than the one asked starts with a note naming those models. A reply's
    model counts as the one asked when its id starts with the provider's model, so a dated
    snapshot of it does too.

    Attributes:
        note: The note, with the other models' names in place of ``{models}``.
    """

    note: ClassVar[str] = (
        "Some earlier replies in this conversation were written by other models ({models}). "
        "Treat what they said and did as history you inherited: check it before relying on "
        "it, and do not take on their promises as yours."
    )

    async def apply(self, ctx: Context) -> None:
        """Note other models' replies in each request that holds any."""
        ctx.on(StreamReply, self.label)

    async def label(
        self, event: StreamReply, proceed: Callable[[StreamReply], Awaitable[object]],
    ) -> object:
        """Start the transcript with the note when other models wrote some of it."""
        asked = event.run.agent.provider.model
        others = sorted(
            {
                message.model
                for message in event.prompt.messages
                if message.role is Role.ASSISTANT
                and message.model
                and not message.model.startswith(asked)
            },
        )
        if not others:
            return await proceed(event)
        said = Text(text=self.note.format(models=", ".join(others)))
        note = Message(role=Role.SYSTEM, parts=[said])
        prompt = event.prompt.model_copy(update={"messages": [note, *event.prompt.messages]})
        return await proceed(replace(event, prompt=prompt))
