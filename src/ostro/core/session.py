"""Session — a conversation with an agent held open, to show to people and to steer.

A run answers one prompt. A session is what an application puts in front of a person: it starts a
run for what they say, or gives it to the run that goes, and shows them what is said and done, as
it happens, however many of them watch.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from contextlib import AsyncExitStack, aclosing
from typing import Any, Self

from pydantic import BaseModel, Field

from ostro.core.agent import Agent
from ostro.core.events import RunTool
from ostro.core.kernel import BasePlugin, Kernel
from ostro.core.messages import (
    Content,
    Message,
    Part,
    Role,
    Text,
    Thinking,
    ToolCall,
    ToolResult,
)
from ostro.core.run import Run


class Entry(BaseModel):
    """One thing said or done in a conversation, as it is shown to people."""

    user: bool = Field(default=False, description="Whether the user said it.")
    part: Part = Field(description="What was said or done.")

    @classmethod
    def of(cls, messages: Sequence[Message]) -> list[Self]:
        """Return the entries of a conversation, but for what Ostro itself put in it."""
        return [
            cls(user=message.role is Role.USER and not isinstance(part, ToolResult), part=part)
            for message in messages
            if not message.summary and not message.automatic
            for part in message.parts
            if not isinstance(part, Text | Thinking) or part.text
        ]

    def joined(self, later: Entry) -> Entry | None:
        """Return this with the piece ``later`` at its end, or None when it is not a piece of it.

        The text and the thinking a model writes come in pieces. What a user says comes whole.
        """
        start, end = self.part, later.part
        if self.user or later.user or start.kind != end.kind:
            return None
        if not isinstance(start, Text | Thinking) or not isinstance(end, Text | Thinking):
            return None
        return Entry(part=start.model_copy(update={"text": start.text + end.text}))


class Session:
    """A conversation with an agent, one run at a time, in a kernel of its own.

    Attributes:
        name: Its id, which the agent's store keeps the conversation under.
        agent: The agent it is with. Another one takes effect with the next run.
        kernel: What its runs happen in, once it is open.
        transcript: Everything said and done in it so far.
        run: The latest run, or None before the first.
        turn: The task that takes the latest run to its end.
    """

    def __init__(self, name: str, agent: Agent[Any]) -> None:
        """Describe the session, without opening it.

        Args:
            name: Its id, which the agent's store keeps it under.
            agent: The agent it is with.
        """
        self.name, self.agent = name, agent
        self.kernel = Kernel()
        self.transcript: list[Entry] = []
        self.run: Run[Any] | None = None
        self.turn: asyncio.Task[None] | None = None
        self.opened = AsyncExitStack()
        self.history: list[Message] = []
        self.shown: set[tuple[str, str]] = set()
        self.watching: set[asyncio.Queue[Entry | None]] = set()

    async def open(self, plugins: Sequence[BasePlugin] = ()) -> None:
        """Open the session with ``plugins`` in its kernel, on what its agent's store holds of it.

        A plugin finds the session as a service, by the session's class.
        """
        if self.agent.store is not None:
            self.transcript = Entry.of(await self.agent.store.load(self.name))
        await self.opened.enter_async_context(self.kernel)
        try:
            self.kernel.root.provide(type(self), self)
            self.kernel.root.on(RunTool, self.follow)
            for plugin in plugins:
                await self.kernel.load(plugin)
        except BaseException:
            await self.opened.aclose()
            raise

    async def close(self, *, stop: bool = True) -> None:
        """End every watch on the session, and close its kernel.

        Args:
            stop: Whether to stop the run that goes, as ``stop`` does. Otherwise it is cut off
                where it is, and ``start(None)`` goes on with it in a session opened later.
        """
        if stop:
            self.stop()
        elif self.turn is not None:
            self.turn.cancel()
        if self.turn is not None:
            await asyncio.wait([self.turn])
        for watcher in self.watching:
            watcher.put_nowait(None)
        await self.opened.aclose()

    @property
    def working(self) -> bool:
        """Whether a run goes."""
        return self.turn is not None and not self.turn.done()

    async def send(self, content: Content) -> Run[Any]:
        """Give the agent what the user says, and return the run that reads it.

        A run that goes takes it, as ``Run.send`` does, and otherwise it starts one. Await
        ``turn`` for the run's end, which raises what failed it.
        """
        for part in Message.parted(content):
            await self.show(Entry(user=True, part=part))
        while self.run is not None and self.turn is not None and not self.turn.done():
            if self.run.send(content):
                return self.run
            await asyncio.wait([self.turn])
        return self.start(content)

    def start(self, content: Content | None) -> Run[Any]:
        """Start a run on ``content``, or with None, on the conversation as it stands.

        That goes on from a run that failed, or that a crash cut off. Only one run goes at a time:
        ``send`` sees to that.
        """
        kept = self.agent.store is not None
        self.run = self.agent.stream(
            content,
            history=() if kept else self.history,
            session=self.name if kept else None,
            kernel=self.kernel,
        )
        self.turn = asyncio.create_task(self.work(self.run))
        self.turn.add_done_callback(lambda turn: turn.cancelled() or turn.exception())
        return self.run

    def stop(self) -> None:
        """Stop the run that goes, if one does, and keep what it did."""
        if self.run is not None and self.working:
            self.run.stop()

    async def work(self, run: Run[Any]) -> None:
        """Take ``run`` to its end, showing what it says and does."""
        try:
            async with aclosing(run.parts):  # type: ignore[type-var]
                async for part in run:
                    await self.show(Entry(part=part))
        finally:
            if run.session is None:
                self.history = run.messages

    async def follow(
        self, event: RunTool, proceed: Callable[[RunTool], Awaitable[ToolResult]],
    ) -> ToolResult:
        """Show a call as it starts and its result as it ends, a subagent's too."""
        await self.show(Entry(part=event.call))
        result = await proceed(event)
        await self.show(Entry(part=result))
        return result

    async def show(self, entry: Entry) -> None:
        """Add ``entry`` to the transcript, and tell of it. One already shown is left out."""
        part = entry.part
        if isinstance(part, ToolCall | ToolResult):
            key = part.kind, part.id if isinstance(part, ToolCall) else part.call_id
            if key in self.shown:
                return
            self.shown.add(key)
        whole = self.transcript[-1].joined(entry) if self.transcript else None
        if whole is None:
            self.transcript.append(entry)
        else:
            self.transcript[-1] = whole
        await self.tell(entry)

    async def tell(self, entry: Entry) -> None:
        """Give ``entry`` to everyone who watches. A session shown elsewhere overrides this."""
        for watcher in self.watching:
            watcher.put_nowait(entry)

    async def watch(self) -> AsyncGenerator[list[Entry]]:
        """Yield the transcript so far, then each entry as it comes, until the session closes.

        The text and the thinking being written come in pieces, which ``Entry.joined`` joins.
        """
        watcher: asyncio.Queue[Entry | None] = asyncio.Queue()
        self.watching.add(watcher)
        try:
            yield list(self.transcript)
            while (entry := await watcher.get()) is not None:
                yield [entry]
        finally:
            self.watching.discard(watcher)
