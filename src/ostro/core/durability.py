"""The base of every durability plugin: what a durable run asks of its engine."""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import BaseModel, Field, TypeAdapter

from ostro.core.kernel import BasePlugin, Context
from ostro.core.messages import Chunk, Message, ToolResult
from ostro.core.prompt import ToolSpec
from ostro.core.skills import Skill
from ostro.core.store import BaseStore
from ostro.core.tools import Tool

if TYPE_CHECKING:
    from ostro.core.events import KeepMessages, RunTool, StreamReply
    from ostro.core.program import BaseProgram
    from ostro.core.run import Run


class Offer(BaseModel):
    """What a worker gives a durable run to start from: what to offer its model, and its history.

    The instructions and skills are what the worker's plugins offer, and the tools are the
    worker's agent's own and its plugins', as the model sees them. A run with a session has its
    tools kept in the agent's store too, so a step can name a tool instead of describing it.

    Attributes:
        listing: Reads and writes a list of tools as JSON.
    """

    listing: ClassVar[TypeAdapter[list[ToolSpec]]] = TypeAdapter(list[ToolSpec])

    instructions: list[str] = Field(
        default_factory=list, description="Parts of the system prompt the worker's plugins add.",
    )
    skills: list[Skill] = Field(
        default_factory=list, description="Skills the worker's plugins offer.",
    )
    tools: list[ToolSpec] = Field(
        default_factory=list, description="Every tool a call can name, as the model sees it.",
    )
    tools_handle: str = Field(
        default="", description="What the store keeps the tools under, in a run with a session.",
    )
    history: list[Message] = Field(
        default_factory=list,
        description="The session's messages the run goes on from, the latest the store holds.",
    )
    start: int = Field(default=0, description="The place in the session the first of them has.")

    def goes_on(self, session: list[Message]) -> None:
        """Have the run go on from ``session``, without what no later request sends.

        That is from its latest summary on, or from its latest prompt when the conversation was
        summed up since, which the run's limits count from.
        """
        summed = max((at for at, message in enumerate(session) if message.summary), default=0)
        prompts = (at for at, message in enumerate(session) if message.starts_run)
        self.start = min(summed, max(prompts, default=summed))
        self.history = session[self.start :]

    async def keep_tools(self, store: BaseStore) -> None:
        """Keep the tools in ``store``, under a handle made from what they say.

        Every run that offers the same tools therefore finds them kept already.
        """
        text = Offer.listing.dump_json(self.tools)
        self.tools_handle = f"tools-{hashlib.sha256(text).hexdigest()}"
        await store.keep_text(self.tools_handle, text.decode())

    @staticmethod
    async def read_tools(store: BaseStore, handle: str) -> dict[str, ToolSpec]:
        """Return the tools ``store`` keeps under ``handle``, by name."""
        tools = Offer.listing.validate_json(await store.read_text(handle))
        return {spec.name: spec for spec in tools}


class BaseDurability(BasePlugin, ABC):
    """Base for a plugin that makes a kernel's runs durable on an engine, such as Temporal.

    It provides itself as the ``BaseDurability`` service, so an engine lists ``BaseDurability``
    in ``provides``. A run that finds one does all its I/O through it, as durable steps the
    engine runs on its workers and keeps the results of: what the run starts from, each model
    reply and each tool call. What the run offers is listed on a worker: the agent's own tools,
    MCP servers' included, and what the worker's plugins offer, such as a workspace's tools and
    the instructions they read there. The step for a reply also keeps the session, so keeping it
    takes no steps of its own. Wrappers on ``StreamReply`` and ``RunTool`` still run around each
    step, in the run, whatever order the plugins loaded in. The rest of the run is the engine's
    workflow code, which does no I/O. An engine that rebuilds a run by replaying it says when it
    is, and gives the time from its own clock, so a plugin that measures the run counts each
    step once. A tool that orchestrates, whose function only starts durable work, runs in the
    workflow code itself.
    """

    async def apply(self, ctx: Context) -> None:
        """Provide this plugin as the kernel's durability."""
        ctx.provide(BaseDurability, self)

    @abstractmethod
    async def reply(self, event: StreamReply) -> Message:
        """Return the model's whole reply to ``event``'s prompt, from a durable step.

        In a run with a session, the step first keeps ``event.run.unkept`` in the agent's store,
        and then the reply when it ``joins`` the conversation. When the run is stopped, this is
        cancelled: it returns the reply as far as it got, cut short, or raises
        ``CancelledError`` when the step kept none.
        """

    @abstractmethod
    async def execute(self, event: RunTool) -> ToolResult:
        """Return the result of ``event``'s tool call, from a durable step.

        A call to one nobody offers runs here with ``RunTool.execute`` instead, and a call to a
        tool that orchestrates runs here with the tool, uncut.
        """

    @abstractmethod
    async def offer(self, run: Run[Any]) -> Offer:
        """Return what a worker gives the run to start from, in one durable step."""

    @abstractmethod
    async def append(self, event: KeepMessages) -> None:
        """Keep the messages no reply followed in the agent's store, in a durable step."""

    @property
    @abstractmethod
    def replaying(self) -> bool:
        """Whether the engine is replaying the run: what happens now already happened once."""

    @abstractmethod
    def now(self) -> float:
        """Return the time in seconds on the engine's clock, which reads the same on a replay."""

    def program(self, run: Run[Any]) -> BaseProgram | None:
        """Return what stands in the run for its provider's program, which runs on a worker.

        It is None for a provider that asks an API. An engine that hosts no program refuses.

        Raises:
            ValueError: The provider runs a program, and this engine hosts none.
        """
        if run.agent.provider.program(run.perform) is not None:
            raise ValueError(f"{type(self).__name__} cannot host {run.agent.provider.name}")
        return None

    async def hand_off(self, run: Run[Any]) -> None:
        """Hand the run off before its next reply, when the engine would have it go on afresh.

        A run handed off ends here, and goes on from its session in a run with no prompt. By
        default no run is handed off.
        """

    @staticmethod
    def toolbox(run: Run[Any]) -> list[Tool]:
        """Return the tools a worker offers a durable run, each to be run on a worker.

        Each holds only what the model sees: a call to it is a durable step, which finds the tool
        again on a worker, so it never runs here. A tool that orchestrates is the agent's own
        instead, to run here, as is another agent.
        """
        orchestrating = run.agent.orchestrating(run)
        return [
            orchestrating.get(spec.name)
            or Tool(
                spec.name,
                spec.description,
                spec.parameters,
                BaseDurability.elsewhere,
                reads_only=spec.reads_only,
                runs_alone=spec.runs_alone,
                acts_on=spec.acts_on,
                edits=spec.edits,
            )
            for spec in run.offer.tools
        ]

    @staticmethod
    async def elsewhere(**arguments: Any) -> str:
        """Stand in for a tool that runs on a worker.

        Raises:
            RuntimeError: Always: a durable run calls its tools as durable steps.
        """
        raise RuntimeError("This tool runs on a worker, as a durable step")

    async def stream(self, event: StreamReply) -> AsyncGenerator[Chunk]:
        """The core of ``StreamReply`` in a durable run: the reply, each part in one chunk."""
        run, message = event.run, await self.reply(event)
        run.kept = run.start + len(run.messages) + event.joins
        return BaseDurability.replay(message.chunks())

    @staticmethod
    async def replay(chunks: list[Chunk]) -> AsyncGenerator[Chunk]:
        """Yield ``chunks`` in order."""
        for chunk in chunks:
            yield chunk
