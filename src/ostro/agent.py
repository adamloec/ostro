"""Agent — a model with its instructions and tools, and the runs that drive it to an answer."""

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from contextlib import AsyncExitStack, nullcontext
from dataclasses import dataclass, field
from typing import Any, ClassVar, cast

from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from ostro.kernel import Call, Kernel, Signal
from ostro.lib.exceptions import LimitError, OutputError, ServiceUnavailableError
from ostro.lib.schema import PromptSchema
from ostro.mcp import BaseServer
from ostro.messages import (
    Chunk,
    Compaction,
    Message,
    Part,
    Role,
    StopReason,
    Text,
    Thinking,
    ToolCall,
    Usage,
)
from ostro.plugins.durability.base import BaseDurability
from ostro.providers import BaseProvider, Capability, Prompt, Settings
from ostro.skills import Skill
from ostro.stores import BaseStore
from ostro.tools import ListTools, RunTool, Tool


@dataclass
class Run[T]:
    """One run of an agent: what it was asked and given, what it added, and its answer.

    A run from ``Agent.stream`` goes as you iterate it. It yields each piece of text and
    reasoning as the model writes it, each tool call as the model makes it, and each tool result
    as the tool returns. ``added`` grows as it goes, and the run is done when the iteration ends.
    ``Agent.run`` returns a run that is done.

    Attributes:
        agent: The agent it is a run of.
        prompt: What the user asked.
        history: The messages the run went on from: those given, or the session's.
        deps: What the tools were given, such as a database or the user.
        session: The session the run belongs to, which the agent's store keeps.
        added: The prompt, each reply, and after a reply that called tools, their results.
        tools: The tools the run offers, by name, once it has listed them.
        durability: The kernel's durability, in a durable run: it keeps the session's messages.
        parts: What the run yields as it goes.
        output: The final answer as the agent's output type, set when the run is done.
    """

    agent: Agent[T] = field(repr=False)
    prompt: str
    history: list[Message] = field(default_factory=list)
    deps: Any = None
    session: str | None = None
    added: list[Message] = field(default_factory=list)
    tools: dict[str, Tool] = field(default_factory=dict, repr=False)
    durability: BaseDurability | None = field(default=None, repr=False)
    parts: AsyncIterator[Part] = field(init=False, repr=False)
    output: T = field(init=False)

    def __aiter__(self) -> AsyncIterator[Part]:
        return self.parts

    async def add(self, message: Message) -> None:
        """Add a message the run produced, and keep it in the session's store at once."""
        self.added.append(message)
        if self.agent.store is None or self.session is None:
            return
        if self.durability is not None:
            await self.durability.append(self, [message])
        else:
            await self.agent.store.append(self.session, [message])

    @property
    def messages(self) -> list[Message]:
        """The whole conversation, to pass as the next run's history."""
        return [*self.history, *self.added]

    @property
    def window(self) -> list[Message]:
        """What the next prompt holds of the conversation: all of it from the latest summary on."""
        conversation = self.messages
        starts = [index for index, message in enumerate(conversation) if message.summary]
        return conversation[starts[-1] if starts else 0 :]

    @property
    def text(self) -> str:
        """The text of the last message: the model's answer, once the run is done."""
        return self.added[-1].text

    @property
    def usage(self) -> Usage:
        """The tokens the run's own replies used, and what they cost."""
        return sum((message.usage for message in self.added if message.usage), Usage())

    @property
    def context_tokens(self) -> int:
        """About how many tokens the next request starts from.

        It is the latest reply's prompt and answer, or after Ostro's own compaction with no reply
        since, the summary's length. A reply in which the provider compacted counts the
        compaction's tokens too. Tool results added after the latest reply are not counted yet.
        """
        for message in reversed(self.window):
            if message.role is Role.ASSISTANT and message.usage:
                return message.usage.total
            if message.summary and message.usage:
                return message.usage.output_tokens
        return 0


@dataclass(frozen=True)
class RunStarted(Signal):
    """A run began, in the kernel scope its replies and tool calls happen in.

    Attributes:
        run: The run.
    """

    run: Run[Any]


@dataclass(frozen=True)
class RunEnded(Signal):
    """A run ended: it answered, failed, or was stopped.

    Attributes:
        run: The run.
        error: What ended it early, or None when it answered. A run whose stream was closed
            before its answer ends with ``GeneratorExit``, and a cancelled one with
            ``CancelledError``.
    """

    run: Run[Any]
    error: BaseException | None


@dataclass(frozen=True)
class StreamReply(Call[AsyncIterator[Chunk]]):
    """Asks the run's model for one reply, which streams back as chunks.

    Wrappers can change the prompt or watch the reply. A durability plugin provides the core
    instead, so the reply comes from a durable step.

    Attributes:
        prompt: What the model is sent.
        run: The run it is a reply in.
    """

    prompt: Prompt
    run: Run[Any]

    @staticmethod
    async def open(event: StreamReply) -> AsyncIterator[Chunk]:
        """The core of the call: stream the reply from the agent's provider."""
        return event.run.agent.provider.stream(event.prompt)


class Agent[T = str](BaseModel):
    """An agent: a provider and the model it asks for, instructions, tools, and the run loop.

    Attributes:
        summarizing: What the model is asked when the conversation is compacted.
        summarized: What the summary opens with, so the model reads it as its own notes.
        wrapping_up: What the model is told before the last reply a run allows.

    ``T`` is the type of its final answer: ``str`` unless ``output`` names another. It keeps no
    state between runs. To go on with a conversation, pass one run's ``messages`` as the next
    one's ``history``, or give the agent a ``store`` and each run the same ``session``. Each run
    happens in its own scope of a kernel. Given none, a run
    makes a private kernel, so an agent needs nothing but its provider. Given a host's kernel, it
    also reaches the tools and wrappers the plugins offer. For a different loop, subclass it and
    override ``loop``.
    """

    summarizing: ClassVar[str] = (
        "Summarize the conversation so far for yourself, to go on from in place of it. Keep the "
        "user's requests, every fact and result you will need, what is done, and what you were "
        "about to do next."
    )
    summarized: ClassVar[str] = "The conversation so far, as you summed it up:\n\n"
    wrapping_up: ClassVar[str] = (
        "This is your last reply in this run, and you can call no more tools. Answer now, "
        "with what you have found, and say what is left undone."
    )

    name: str = Field(
        default="agent",
        description="The agent's name, by which a durable run's workers find it again.",
    )
    provider: BaseProvider = Field(
        description="The provider and the model it asks for, such as "
        "Anthropic(model=\"claude-opus-5-5\", api_key=...).",
    )
    instructions: str = Field(
        default="", description="The system prompt, sent ahead of the conversation when set.",
    )
    settings: Settings = Field(
        default_factory=Settings,
        description="How the model is asked for each reply: its effort, token limit, sampling, "
        "thinking display, stop sequences and caching.",
    )
    max_turns: int = Field(
        default=50,
        description="The most replies one run asks for. Before the last, the model is told to "
        "answer, and may call no tools in it.",
    )
    tools: list[Tool | BaseServer] = Field(
        default_factory=list,
        description="Tools for this agent's runs, offered alongside any a kernel's plugins offer: "
        "a tool, or an MCP server, whose tools each run lists. A run opens a server that is not "
        "open and closes it when the run ends.",
    )
    skills: list[Skill] = Field(
        default_factory=list,
        description="Skills the model may read when a task calls for them. Their names and "
        "descriptions join the instructions, and the skill tool reads them.",
    )
    output: type[T] = Field(
        default=cast("type[T]", str),
        description="The type of the final answer: str for free text, or a type pydantic "
        "validates, such as a model, which the answer must match as JSON. A provider that can "
        "constrain output to a schema is asked to; an answer that does not fit goes back to the "
        "model with the validation error, within max_turns.",
    )
    token_budget: int | None = Field(
        default=None,
        description="The most tokens one run's replies may use, summed. A run past it stops "
        "with LimitError. None sets no limit.",
    )
    compact_at_tokens: int | None = Field(
        default=None,
        description="The size, in tokens, at which the conversation is compacted, and later "
        "prompts start from the summary. A provider that compacts natively does it itself when "
        "this is at least its compaction_floor; otherwise the model is asked to sum the "
        "conversation up first. None never compacts.",
    )
    cost_budget_usd: float | None = Field(
        default=None,
        description="The most one run's replies may cost, in US dollars, summed. A run past it "
        "stops with LimitError. It needs the provider's price. None sets no limit.",
    )
    store: BaseStore | None = Field(
        default=None,
        description="Where sessions are kept. A run given a session goes on from what the store "
        "holds for it, and adds each message to it as the message completes.",
    )

    def stream(
        self,
        prompt: str,
        *,
        history: Sequence[Message] = (),
        session: str | None = None,
        deps: Any = None,
        kernel: Kernel | None = None,
    ) -> Run[T]:
        """Start a run on ``prompt`` that goes as you iterate it.

        Args:
            prompt: What the user asks.
            history: The conversation to go on from, such as an earlier run's ``messages``.
            session: The session to go on with, kept in the agent's ``store``, in place of a
                history.
            deps: What the tools need from the caller, such as a database or the user, given to
                each tool that takes ``deps`` and to ``RunTool`` wrappers.
            kernel: The kernel to run in, for what its plugins offer. None runs in a private one.

        Raises:
            ValueError: A session was given to an agent with no store, or with a history, or
                the agent has a cost budget and no price for its model.
        """
        if session is not None and (self.store is None or history):
            raise ValueError("A session needs an agent with a store, and takes no history")
        if self.cost_budget_usd is not None and self.provider.price is None:
            raise ValueError(f"A cost budget needs a price for {self.provider.model}")
        run: Run[T] = Run(self, prompt, list(history), deps, session)
        run.parts = self.loop(run, kernel)
        return run

    async def run(
        self,
        prompt: str,
        *,
        history: Sequence[Message] = (),
        session: str | None = None,
        deps: Any = None,
        kernel: Kernel | None = None,
    ) -> Run[T]:
        """Run the agent on ``prompt`` until the model answers, and return the finished run.

        It takes the same arguments as ``stream``.

        Raises:
            ValueError: A session was given to an agent with no store, or with a history, or
                the agent has a cost budget and no price for its model.
            ProviderError: The provider refused the request or broke off a reply.
            OutputError: No answer fit the output type within ``max_turns``.
        """
        run = self.stream(prompt, history=history, session=session, deps=deps, kernel=kernel)
        async for _ in run:
            pass
        return run

    async def toolbox(self, servers: AsyncExitStack) -> list[Tool]:
        """Return the agent's own tools: each tool, each MCP server's, and the skill reader.

        Args:
            servers: Where each MCP server among the tools is opened, to close with it.
        """
        offered: list[Tool] = []
        for entry in self.tools:
            if isinstance(entry, BaseServer):
                await servers.enter_async_context(entry)
                offered.extend(await entry.tools())
            else:
                offered.append(entry)
        return [*offered, *([Skill.tool(self.skills)] if self.skills else [])]

    async def loop(self, run: Run[T], kernel: Kernel | None) -> AsyncGenerator[Part]:
        """Run the model until it answers, yielding what happens as it happens.

        Each reply is a ``StreamReply`` call, and streams as text and thinking parts holding
        just what each chunk added. A reply's tool calls are yielded, then run together, each
        through ``RunTool``; their results go back as one message and are yielded in the order
        of the calls. A call to a tool nobody offers comes back as an error the model reads. A
        reply without calls is the answer, validated as ``output``; one that does not fit goes
        back with the error. A conversation past ``compact_at_tokens`` is compacted by the
        provider as it replies when it compacts natively, and its compaction is yielded once the
        reply is whole; otherwise it is summed up before the request. After each reply, a run
        past ``token_budget`` or ``cost_budget_usd`` stops. Each reply's usage carries its cost
        when the provider has a price. The MCP servers among the tools stay open until the run
        ends. When the kernel has a ``BaseDurability`` plugin, it runs each reply and each tool
        call as a durable step, inside whatever wrappers the calls have, and each reply comes
        back whole. ``RunStarted`` is emitted before anything else, and ``RunEnded`` once the run
        is over, however it ends.

        Args:
            run: The run to drive. A session's history is loaded into it first. The prompt,
                each reply and each message of tool results are added as they complete, and its
                ``output`` is set at the end.
            kernel: The kernel to run in. None runs in a private one, closed when the run ends.

        Raises:
            ProviderError: The provider refused the request or broke off a reply.
            OutputError: No answer fit the output type within ``max_turns``.
            LimitError: The run used more tokens than ``token_budget``, or cost more than
                ``cost_budget_usd``.
        """
        async with (
            nullcontext(kernel) if kernel else Kernel() as host,
            host.root.scope() as ctx,
            AsyncExitStack() as servers,
        ):
            await ctx.emit(RunStarted(run))
            failure: BaseException | None = None
            try:
                try:
                    durability = ctx.get(BaseDurability)
                except ServiceUnavailableError:
                    durability = None
                run.durability = durability
                own = await (durability.toolbox(run) if durability else self.toolbox(servers))
                ctx.on(ListTools, ListTools.offering(*own))
                replying = durability.stream if durability else StreamReply.open
                executing = durability.execute if durability else RunTool.execute
                listed = await ctx.call(ListTools(), ListTools.nothing)
                run.tools = {tool.name: tool for tool in listed}
                specs = [tool.spec() for tool in listed]
                catalog = Skill.catalog(self.skills)
                briefing = "\n\n".join(filter(None, [self.instructions, catalog]))
                lead = [Message(role=Role.SYSTEM, parts=[Text(text=briefing)])] if briefing else []
                adapter = TypeAdapter(self.output)
                typed = self.output is not str
                schema = PromptSchema.of(self.output) if typed else None
                validate = adapter.validate_python if schema is None else adapter.validate_json
                native = (
                    self.compact_at_tokens is not None
                    and Capability.COMPACTION in self.provider.capabilities
                    and self.compact_at_tokens >= self.provider.compaction_floor
                )
                if self.store is not None and run.session is not None:
                    loading = durability.load(run) if durability else self.store.load(run.session)
                    run.history = await loading
                await run.add(Message(role=Role.USER, parts=[Text(text=run.prompt)]))
                for turn in range(self.max_turns):
                    window = run.window
                    size = run.context_tokens
                    if (
                        not native
                        and self.compact_at_tokens is not None
                        and size >= self.compact_at_tokens
                    ):
                        asking = Message(role=Role.USER, parts=[Text(text=self.summarizing)])
                        recap = Message(role=Role.ASSISTANT)
                        summing = Prompt(messages=[*lead, *window, asking], **dict(self.settings))
                        async for chunk in await ctx.call(StreamReply(summing, run), replying):
                            recap.absorb(chunk)
                        recap.usage = self.provider.charge(recap.usage)
                        notes: list[Part] = [Text(text=self.summarized + recap.text)]
                        summary = Message(
                            role=Role.USER, parts=notes, usage=recap.usage, summary=True,
                        )
                        await run.add(summary)
                        window = [summary]
                    last = turn == self.max_turns - 1
                    if last:
                        note = Message(role=Role.USER, parts=[Text(text=self.wrapping_up)])
                        await run.add(note)
                        window = [*window, note]
                    prompt = Prompt(
                        messages=[*lead, *window],
                        tools=specs,
                        use_tools=not last,
                        output=schema,
                        compact_at_tokens=self.compact_at_tokens if native else None,
                        **dict(self.settings),
                    )
                    reply = Message(role=Role.ASSISTANT)
                    async for chunk in await ctx.call(StreamReply(prompt, run), replying):
                        reply.absorb(chunk)
                        opened = chunk.part.text if isinstance(chunk.part, Text | Thinking) else ""
                        piece = reply.parts[chunk.index] if opened or chunk.text else None
                        if isinstance(piece, Text | Thinking):
                            yield type(piece)(text=opened + chunk.text)
                    reply.usage = self.provider.charge(reply.usage)
                    await run.add(reply)
                    if reply.summary:
                        for part in reply.parts:
                            if isinstance(part, Compaction):
                                yield part
                    used = run.usage
                    if self.token_budget is not None and used.total > self.token_budget:
                        raise LimitError(
                            f"The run used {used.total} tokens, past its budget of "
                            f"{self.token_budget}",
                            context={"budget": self.token_budget, "used": used.total},
                        )
                    spent = used.cost_usd or 0
                    if self.cost_budget_usd is not None and spent > self.cost_budget_usd:
                        raise LimitError(
                            f"The run cost ${used.cost_usd:.4f}, past its budget of "
                            f"${self.cost_budget_usd:g}",
                            context={"budget_usd": self.cost_budget_usd, "used_usd": used.cost_usd},
                        )
                    calls = [part for part in reply.parts if isinstance(part, ToolCall)]
                    if reply.stop is not StopReason.TOOL_CALLS or not calls:
                        try:
                            run.output = validate(run.text)
                        except ValidationError as error:
                            retry = Text(text=f"The answer does not fit the output schema. {error}")
                            await run.add(Message(role=Role.USER, parts=[retry]))
                            continue
                        return
                    for call in calls:
                        yield call
                    requests = [RunTool(call, run.tools.get(call.name), run) for call in calls]
                    results = await asyncio.gather(
                        *(ctx.call(request, executing) for request in requests),
                    )
                    await run.add(Message(role=Role.USER, parts=list(results)))
                    for result in results:
                        yield result
                if schema is not None:
                    raise OutputError(
                        f"No answer fit {self.output.__name__} within {self.max_turns} turns",
                        context={"output": self.output.__name__, "turns": self.max_turns},
                    )
                run.output = validate(run.text)
            except BaseException as error:
                failure = error
                raise
            finally:
                await ctx.emit(RunEnded(run, failure))
