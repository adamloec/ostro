"""Events — what happens in a run that a plugin can wrap or hear.

A plugin wraps a ``Call`` or a ``Listing`` to change what it does or gives, and hears a ``Signal``.
"""

from collections.abc import AsyncGenerator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ostro.core.durability import BaseDurability
from ostro.core.kernel import Call, Listing, Signal
from ostro.core.messages import (
    Chunk,
    Message,
    Text,
    ToolCall,
    ToolResult,
)
from ostro.core.prompt import Prompt
from ostro.core.skills import Skill
from ostro.core.tools import Tool

if TYPE_CHECKING:
    from ostro.core.run import Run


@dataclass(frozen=True)
class StartRun(Call[None]):
    """Starts a run, in the kernel scope its replies and tool calls happen in.

    The core lists the run's instructions, skills and tools, opening the agent's MCP servers,
    and loads the session's history. A wrapper acts as the run starts, around all of it.

    Attributes:
        run: The run.
    """

    run: Run[Any]

    @staticmethod
    async def open(event: StartRun) -> None:
        """The core of the call: list what the run offers, and load its history.

        What plugins offer lists ahead of the agent's own. In a durable run, the tools and the
        history come from one durable step, and what the worker's plugins offer lists between
        the kernel's plugins and the agent's own.
        """
        run = event.run
        agent, durable, ctx = run.agent, run.durability, run.context
        if durable:
            run.offer = await durable.offer(run)
        own = filter(None, [agent.instructions])
        run.instructions = await ListInstructions.listed(ctx, *run.offer.instructions, *own)
        run.skills = await ListSkills.listed(ctx, *run.offer.skills, *agent.skills)
        if durable:
            tools = BaseDurability.toolbox(run)
        else:
            tools = await agent.toolbox(run.servers, run.skills)
        run.tools = {tool.name: tool for tool in await ListTools.listed(ctx, *tools)}
        if agent.store is not None and run.session is not None:
            run.history = run.offer.history if durable else await agent.store.load(run.session)
            run.start = run.offer.start
            run.kept = run.start + len(run.history)


@dataclass(frozen=True)
class ListInstructions(Listing[str]):
    """Asks for what a run's model is told to work by, each a part of its system prompt.

    A plugin adds a part by wrapping it, ahead of the agent's own instructions.
    """


@dataclass(frozen=True)
class ListSkills(Listing[Skill]):
    """Asks for every skill a run may read: a plugin offers its skills by wrapping it."""


@dataclass(frozen=True)
class ListTools(Listing[Tool]):
    """Asks for every tool a run may use: a plugin offers its tools by wrapping it."""


@dataclass(frozen=True)
class ContextRead(Signal):
    """How full a run's context is, emitted before each request to its model.

    A reading after a compaction comes with the request that follows it, so a context meter
    drops as the conversation is summed up.

    Attributes:
        run: The run, or None where a durable run's worker publishes the reading: there, what
            the workflow gave its workers says which run it is.
        tokens: About how many tokens the request starts from, as ``Run.context_tokens`` counts
            them.
        window: The model's context window, in tokens, or None when the provider does not know
            it.
    """

    run: Run[Any] | None
    tokens: int
    window: int | None


@dataclass(frozen=True)
class StreamReply(Call[AsyncGenerator[Chunk]]):
    """Asks the run's model for one reply, which streams back as chunks.

    Wrappers can change the prompt or watch the reply. A durability plugin provides the core
    instead, so the reply comes from a durable step.

    Attributes:
        prompt: What the model is sent.
        run: The run it is a reply in.
        joins: Whether the reply joins the conversation, as every one does but the one that sums
            it up. Change an event with ``dataclasses.replace``, which carries this along.
    """

    prompt: Prompt
    run: Run[Any]
    joins: bool

    @staticmethod
    async def open(event: StreamReply) -> AsyncGenerator[Chunk]:
        """The core of the call: stream the reply from the agent's provider, through its ledger."""
        return event.run.ask(event.prompt)


@dataclass(frozen=True)
class RunTool(Call[ToolResult]):
    """Runs one tool call. Wrappers can watch it, approve or refuse it, or trim what it returns.

    Attributes:
        call: The model's call.
        tool: The offered tool it names, or None when no tool has that name.
        run: The run the call belongs to: its agent, whose ``scopes`` say who it runs for, and
            what it has added so far, the reply holding this call included.
    """

    call: ToolCall
    tool: Tool | None
    run: Run[Any]

    @staticmethod
    async def execute(event: RunTool) -> ToolResult:
        """The core of the call: run the tool in its run, or report an unknown one."""
        if event.tool is None:
            missing = Text(text=f"No tool is named {event.call.name}")
            return ToolResult(call_id=event.call.id, content=[missing], is_error=True)
        return await event.run.use(event.tool, event.call)


@dataclass(frozen=True)
class ToolCallEnded(Signal):
    """A tool call ended, and no plugin will change its result any more.

    It is emitted whether the tool ran, a plugin refused it, or the run was stopped before it
    finished. A call whose error ends the run has no result, and emits nothing.

    Attributes:
        call: The model's call, as the model made it.
        result: What the model reads as its result.
        run: The run the call belongs to.
    """

    call: ToolCall
    result: ToolResult
    run: Run[Any]


@dataclass(frozen=True)
class KeepMessages(Call[None]):
    """Keeps messages a run added in its session's store, as each is added.

    In a durable run, the step for each reply keeps them instead, with the reply. This is then
    called once at most, when the run ends with messages no reply followed, and the durability
    provides its core.

    Attributes:
        messages: The messages.
        at: The place in the session the first of them goes.
        run: The run that added them, which has a session and an agent with a store.
    """

    messages: list[Message]
    at: int
    run: Run[Any]

    @staticmethod
    async def append(event: KeepMessages) -> None:
        """The core of the call: append the messages to the agent's store."""
        store, session = event.run.agent.store, event.run.session
        if store is not None and session is not None:
            await store.append(session, event.messages, event.at)


@dataclass(frozen=True)
class RunEnded(Signal):
    """A run ended: it answered, failed, or was stopped.

    Attributes:
        run: The run.
        error: What ended it early, or None when it answered. A run whose stream was closed
            before its answer ends with ``GeneratorExit``, a cancelled one with
            ``CancelledError``, and a durable one handed off with what its engine raised to end
            it, such as Temporal's ``ContinueAsNewError``.
    """

    run: Run[Any]
    error: BaseException | None
