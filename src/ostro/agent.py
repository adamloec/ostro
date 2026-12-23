"""Agent — a model with its instructions and tools, and the runs that drive it to an answer."""

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Sequence
from contextlib import AsyncExitStack, aclosing, asynccontextmanager, nullcontext
from copy import deepcopy
from dataclasses import dataclass, field
from itertools import groupby
from typing import Any, ClassVar, cast

from pydantic import BaseModel, Field, TypeAdapter, field_validator

from ostro.kernel import Call, Context, Kernel, Listing, Signal
from ostro.ledgers import BaseLedger
from ostro.lib.exceptions import LimitError, OutputError, ServiceUnavailableError
from ostro.lib.schema import AnswerSchema, PromptSchema
from ostro.mcp import BaseServer
from ostro.messages import (
    Chunk,
    Compaction,
    Content,
    File,
    Message,
    Part,
    Role,
    StopReason,
    Text,
    ToolCall,
    ToolResult,
    Usage,
)
from ostro.plugins.durability.base import BaseDurability, Offer
from ostro.providers import BaseProvider, Capability, Prompt, Settings
from ostro.skills import ListSkills, Skill
from ostro.stores import BaseStore
from ostro.tools import KeptResult, ListTools, RunTool, Tool


@dataclass
class Run[T]:
    """One run of an agent: what it was asked and given, what it added, and its answer.

    A run from ``Agent.stream`` goes as you iterate it. It yields each piece of text and
    reasoning as the model writes it, each tool call as the model makes it, and each tool result
    as the tool returns. ``added`` grows as it goes, and the run is done when the iteration ends.
    ``Agent.run`` returns a run that is done.

    Attributes:
        agent: The agent it is a run of.
        prompt: What the user asked, or None to go on from the history or session as it stands,
            asking for the next reply. Such a run counts its turns and spending from the
            history's latest prompt.
        history: The messages the run went on from: those given, or the session's. A durable run
            leaves out what the session's latest summary covers.
        start: The place in the session the first of its messages has.
        session: The session the run belongs to, which the agent's store keeps.
        added: The prompt, each reply, and after a reply that called tools, their results.
        instructions: What the run's model is told to work by, each a part of its system prompt,
            once the run has listed them.
        skills: The skills the run's model may read, once the run has listed them.
        tools: The tools the run offers, by name, once it has listed them.
        servers: Where the agent's MCP servers are opened, to close when the run ends.
        kept: How many messages the session's store holds.
        durability: The kernel's durability, in a durable run.
        offer: What a worker gave a durable run to start from.
        context: The kernel scope the run happens in, once it is open.
        parts: What the run yields as it goes.
        output: The final answer as the agent's output type, set when the run is done. A run
            stopped before its answer has none.
        stopped: Whether ``stop`` was called.
        sent: What ``send`` gave the run that has not joined the conversation yet.
        over: Whether the run takes no more messages: it has its answer, was stopped, or failed.
        scopes: What the run is waiting for now, for ``stop`` to end.
        unfinished: What the model reads as the result of a tool call the run was stopped in.

    Raises:
        ValueError: It has a session but its agent has no store, or both a session and a
            history, or neither and no prompt, or its agent has a cost budget and no price for
            its model.
    """

    unfinished: ClassVar[str] = "The run was stopped before this call finished."

    agent: Agent[T] = field(repr=False)
    prompt: Content | None
    history: list[Message] = field(default_factory=list)
    session: str | None = None
    added: list[Message] = field(default_factory=list)
    instructions: list[str] = field(default_factory=list, repr=False)
    skills: list[Skill] = field(default_factory=list, repr=False)
    tools: dict[str, Tool] = field(default_factory=dict, repr=False)
    servers: AsyncExitStack = field(default_factory=AsyncExitStack, repr=False)
    start: int = field(default=0, repr=False)
    kept: int = field(default=0, repr=False)
    durability: BaseDurability | None = field(default=None, repr=False)
    offer: Offer = field(default_factory=Offer, repr=False)
    context: Context = field(init=False, repr=False)
    parts: AsyncIterator[Part] = field(init=False, repr=False)
    output: T = field(init=False)
    stopped: bool = False
    sent: list[Message] = field(default_factory=list, repr=False)
    over: bool = False
    scopes: set[asyncio.Timeout] = field(default_factory=set, repr=False)

    def __post_init__(self) -> None:
        """Refuse a run its agent cannot keep or pay for."""
        if self.session is not None and (self.agent.store is None or self.history):
            raise ValueError("A session needs an agent with a store, and takes no history")
        if self.prompt is None and self.session is None and not self.history:
            raise ValueError("A run with no prompt goes on from a history or a session")
        if self.agent.cost_budget_usd is not None and self.agent.provider.price is None:
            raise ValueError(f"A cost budget needs a price for {self.agent.provider.model}")

    def __aiter__(self) -> AsyncIterator[Part]:
        return self.parts

    def stop(self) -> None:
        """Stop the run at once, and keep what it wrote so far. A run that is over stays as it is.

        The reply being written joins the conversation with the text it has, if any, and its
        ``stop`` is ``STOPPED``. A tool call still running is cancelled, and its result says so. The
        iteration then ends with no ``output``, and the conversation can go on in a later run.
        Call it from the event loop the run goes in: in a durable run, from its workflow.
        """
        self.stopped = self.over = True
        for scope in self.scopes:
            scope.reschedule(asyncio.get_running_loop().time())

    def send(self, content: Content) -> bool:
        """Send the run a message as it goes, and return whether it took it.

        The message joins the conversation once the reply being written and its tool calls are
        done, and the model reads it with the next reply. A run that has just answered goes on to
        answer the message too, and its ``output`` is its last answer. The message brings no turns
        or budget of its own: one sent as the run writes the last reply ``max_turns`` allows, or
        is stopped before reading it, ends the conversation unanswered, for the next run to
        answer. Call it from the event loop the run goes in: in a durable run, from its workflow.

        Returns:
            False when the run is over, and the message is for a new run.
        """
        if self.over:
            return False
        self.sent.append(Message(role=Role.USER, parts=[*Message.parted(content)]))
        return True

    async def receive(self) -> None:
        """Add what was sent to the run to the conversation, each a message of its own.

        A run that is over answers none of it, so there each is marked as a prompt to start from.
        """
        while self.sent:
            message = self.sent.pop(0)
            message.starts_run = self.over
            await self.add(message)

    async def unless_stopped[R](self, work: Awaitable[R], instead: R) -> R:
        """Return what ``work`` returns, or once the run is stopped, cancel it for ``instead``."""
        scope = asyncio.timeout(None)
        self.scopes.add(scope)
        try:
            async with scope:
                return await work
        except TimeoutError:
            if not scope.expired():
                raise
            return instead
        finally:
            self.scopes.remove(scope)

    async def add(self, message: Message) -> None:
        """Add a message the run produced, and keep it in the session's store at once.

        In a durable run, the step for the next reply keeps it.
        """
        self.added.append(message)
        if self.durability is None:
            await self.keep()

    async def keep(self) -> None:
        """Keep what the session's store does not hold yet, through ``KeepMessages``."""
        if not self.unkept:
            return
        core = self.durability.append if self.durability else KeepMessages.append
        await self.context.call(KeepMessages(self.unkept, self.kept, self), core)
        self.kept = self.start + len(self.messages)

    @asynccontextmanager
    async def opened(self, ctx: Context) -> AsyncGenerator[Run[T]]:
        """Set the run up in the kernel scope ``ctx``, for as long as it goes.

        It finds the kernel's durability and starts the run through ``StartRun``. Once the run is
        over, however it ends, what was sent to it joins the conversation, what its session's
        store lacks is kept, its servers are closed, and ``RunEnded`` is emitted.
        """
        self.context = ctx
        try:
            self.durability = ctx.get(BaseDurability)
        except ServiceUnavailableError:
            self.durability = None
        failure: BaseException | None = None
        try:
            async with self.servers:
                await ctx.call(StartRun(self), StartRun.open)
                try:
                    yield self
                finally:
                    while self.sent or self.unkept:
                        await self.receive()
                        await self.keep()
        except BaseException as error:
            failure = error
            raise
        finally:
            self.over = True
            await ctx.emit(RunEnded(self, failure))

    async def reply(self, prompt: Prompt, *, joins: bool = True) -> AsyncGenerator[Chunk]:
        """Ask the model for a reply to ``prompt`` through ``StreamReply``, and yield its chunks.

        They end early when the run is stopped, and a run stopped already asks for none. A
        durable reply comes once its step has ended, and is kept, so all of it is yielded.
        ``ContextRead`` is emitted first. In a durable run, the durability may hand the run off
        before it.

        Args:
            prompt: What the model is sent.
            joins: Whether the caller adds the reply to the conversation as it comes. One that
                sums the conversation up does not join it: the summary made of it does.
        """
        if self.stopped:
            return
        if self.durability:
            await self.durability.hand_off(self)
        window = self.agent.provider.context_window
        await self.context.emit(ContextRead(self, self.context_tokens, window))
        core = self.durability.stream if self.durability else StreamReply.open
        asking = self.context.call(StreamReply(prompt, self, joins), core)
        chunks = await self.unless_stopped(asking, None)
        if chunks is None:
            return
        async with aclosing(chunks):
            while chunk := await self.unless_stopped(anext(chunks, None), None):
                yield chunk
                if self.stopped and self.durability is None:
                    return

    async def execute(self, calls: list[ToolCall]) -> list[ToolResult]:
        """Run ``calls`` together, and add their results as one message.

        A call to a tool that ``runs_alone`` starts once those before it are done, and those
        after it wait for it.

        Returns:
            The results, in the order of the calls.
        """
        alone = {name for name, tool in self.tools.items() if tool.runs_alone}
        results: list[ToolResult] = []
        for in_turn, batch in groupby(calls, lambda call: call.name in alone):
            if in_turn:
                results.extend([await self.perform(call) for call in batch])
            else:
                results.extend(await asyncio.gather(*map(self.perform, batch)))
        await self.add(Message(role=Role.USER, parts=list(results)))
        return results

    async def perform(self, call: ToolCall) -> ToolResult:
        """Run ``call`` through ``RunTool``, and return its result.

        A call to a tool nobody offers comes back as an error the model reads, as does one the
        run is stopped in or before. In a durable run, the call is a durable step.
        """
        said = Text(text=self.unfinished)
        unfinished = ToolResult(call_id=call.id, content=[said], is_error=True)
        if self.stopped:
            return unfinished
        event = RunTool(call, self.tools.get(call.name), self)
        core = self.durability.execute if self.durability else RunTool.execute
        return await self.unless_stopped(self.context.call(event, core), unfinished)

    @property
    def briefing(self) -> list[Message]:
        """The system message every prompt opens with: the instructions, then the skills' catalog.

        Empty when the run has neither.
        """
        text = "\n\n".join(filter(None, [*self.instructions, Skill.catalog(self.skills)]))
        return [Message(role=Role.SYSTEM, parts=[Text(text=text)])] if text else []

    @property
    def messages(self) -> list[Message]:
        """The whole conversation, to pass as the next run's history."""
        return [*self.history, *self.added]

    @property
    def unkept(self) -> list[Message]:
        """The latest messages, which the session's store lacks: none without a session."""
        return self.messages[self.kept - self.start :] if self.session is not None else []

    @property
    def window(self) -> list[Message]:
        """What the next prompt holds of the conversation: all of it from the latest summary on."""
        conversation = self.messages
        starts = [index for index, message in enumerate(conversation) if message.summary]
        return conversation[starts[-1] if starts else 0 :]

    @property
    def since_prompt(self) -> list[Message]:
        """The conversation from its latest prompt on, which ``max_turns`` and the budgets count.

        It is what the run added, and for a run resumed with no prompt, what its history holds
        after its latest prompt too. A history that marks no prompt adds nothing to it.
        """
        conversation = self.messages
        starts = [index for index, message in enumerate(conversation) if message.starts_run]
        return conversation[starts[-1] :] if starts else self.added

    @property
    def turns(self) -> int:
        """How many of its agent's ``max_turns`` the run has used: the replies since its prompt."""
        return sum(message.role is Role.ASSISTANT for message in self.since_prompt)

    @property
    def text(self) -> str:
        """The text of the latest reply: the model's answer, once the run is done."""
        replies = (message for message in reversed(self.added) if message.role is Role.ASSISTANT)
        reply = next(replies, None)
        return reply.text if reply else ""

    @property
    def usage(self) -> Usage:
        """The tokens the run's own replies used, and what they cost.

        A run resumed with no prompt counts only its own: its budgets count ``since_prompt``.
        """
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
        return event.run.agent.ask(event.prompt)


class Agent[T = str](BaseModel):
    """An agent: a provider and the model it asks for, instructions, tools, and the run loop.

    Attributes:
        summarizing: What the model is asked when the conversation is compacted.
        summarized: What the summary opens with, so the model reads it as its own notes.
        wrapping_up: What the model is told before the last reply a run allows.

    ``T`` is the type of its final answer: ``str`` unless ``output`` names another. It keeps no
    state between runs, and costs next to nothing to make, so make one for each request when its
    tools hold what only that request has, such as the signed-in user. To go on with a
    conversation, pass one run's ``messages`` as the next one's ``history``, or give the agent a
    ``store`` and each run the same ``session``. Each run happens in its own scope of a kernel.
    Given none, a run makes a private kernel, so an agent needs nothing but its provider. Given a
    host's kernel, it also reaches the tools and wrappers the plugins offer. For a different
    loop, subclass it and override ``loop``, which builds on ``Run.opened``, ``Run.receive``,
    ``Run.reply``, ``Run.execute`` and the agent's ``prompt``, ``compact``, ``limit`` and
    ``answer``.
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
    output: type[T] | dict[str, Any] = Field(
        default=cast("type[T]", str),
        description="What the final answer is: str for free text, or a type pydantic validates, "
        "such as a model, which the answer must match as JSON. A JSON schema gives the answer as "
        "plain JSON values, for a shape known only as the program runs. A provider that can "
        "constrain output to a schema is asked to; an answer that does not fit goes back to the "
        "model with what is wrong, within max_turns.",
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
    ledger: BaseLedger | None = Field(
        default=None,
        description="Where spending is kept across runs, against limits such as a user's or a "
        "team's. Each request to the model is refused once one of the agent's scopes has spent "
        "its limit, and each reply's cost is charged to every one. It needs scopes, and the "
        "provider's price.",
    )
    scopes: list[str] = Field(
        default_factory=list,
        description="Who the agent runs for, by name, such as a user and their team. The ledger "
        "charges each, and a plugin reads them from a run's agent, such as to approve a call.",
    )
    load_file: Callable[[File], Awaitable[File | Text]] | None = Field(
        default=None,
        description="Finds the file each File given by its url stands for, such as in private "
        "storage. It is called before every request, for each url in the conversation, and what "
        "it returns is sent in place of the file: the file with its bytes, or with a link that "
        "works now, or text, such as that it is gone. The "
        "conversation keeps the file as it was given. In a durable run it is called on the "
        "worker. None sends the url to the provider.",
    )
    result_chars: int | None = Field(
        default=None,
        description="The most text, in characters, a tool result gives the model, unless its "
        "tool sets its own. A longer one is cut to its start. With a store, the whole text is "
        "kept there under a handle, and the read_result tool reads on from it, this many "
        "characters at a time. None cuts only the results of tools that set a limit.",
    )

    def stream(
        self,
        prompt: Content | None,
        *,
        history: Sequence[Message] = (),
        session: str | None = None,
        kernel: Kernel | None = None,
    ) -> Run[T]:
        """Start a run on ``prompt`` that goes as you iterate it.

        Args:
            prompt: What the user asks: text, or text and files such as images and PDFs. None
                goes on from the history or session as it stands, asking for the next reply: one
                that ends with a prompt or tool results.
                Such a run counts its turns and spending from the history's latest prompt, so a
                run handed off mid-way keeps its limits.
            history: The conversation to go on from, such as an earlier run's ``messages``.
            session: The session to go on with, kept in the agent's ``store``, in place of a
                history.
            kernel: The kernel to run in, for what its plugins offer. None runs in a private one.

        Raises:
            ValueError: A session was given to an agent with no store, or with a history, or
                neither was given with no prompt, or the agent has a cost budget and no price
                for its model.
        """
        run: Run[T] = Run(self, prompt, list(history), session)
        run.parts = self.loop(run, kernel)
        return run

    async def preview(
        self,
        prompt: Content | None,
        *,
        history: Sequence[Message] = (),
        session: str | None = None,
        kernel: Kernel | None = None,
    ) -> Prompt:
        """Return the next request a run on ``prompt`` would send the model, without sending it.

        The run starts as a real one does: the kernel's plugins add their instructions, skills
        and tools, and a session's history loads. Nothing is kept in the store, the model is not
        called, and the conversation is not compacted. It takes the same arguments as ``stream``.

        Raises:
            ValueError: A session was given to an agent with no store, or with a history, or
                neither was given with no prompt, or the agent has a cost budget and no price
                for its model.
        """
        run: Run[T] = Run(self, prompt, list(history), session)
        async with (
            nullcontext(kernel) if kernel else Kernel() as host,
            host.root.scope() as ctx,
            run.opened(ctx),
        ):
            run.session = None
            if prompt is not None:
                await run.add(Agent.asking(prompt))
            return self.prompt(run, last=run.turns == self.max_turns - 1)

    async def run(
        self,
        prompt: Content | None,
        *,
        history: Sequence[Message] = (),
        session: str | None = None,
        kernel: Kernel | None = None,
    ) -> Run[T]:
        """Run the agent on ``prompt`` until the model answers, and return the finished run.

        It takes the same arguments as ``stream``.

        Raises:
            ValueError: A session was given to an agent with no store, or with a history, or
                neither was given with no prompt, or the agent has a cost budget and no price
                for its model.
            ProviderError: The provider refused the request or broke off a reply.
            OutputError: No answer fit the output type within ``max_turns``.
        """
        run = self.stream(prompt, history=history, session=session, kernel=kernel)
        async for _ in run:
            pass
        return run

    async def toolbox(self, servers: AsyncExitStack, skills: Sequence[Skill]) -> list[Tool]:
        """Return the agent's own tools: each tool, each MCP server's, and the readers.

        The skill reader comes with skills, and ``read_result`` with a store and ``result_chars``.

        Args:
            servers: Where each MCP server among the tools is opened, to close with it.
            skills: The skills the skill reader reads: none leaves it out.
        """
        offered: list[Tool] = []
        for entry in self.tools:
            if isinstance(entry, BaseServer):
                await servers.enter_async_context(entry)
                offered.extend(await entry.tools())
            else:
                offered.append(entry)
        store, chars = self.store, self.result_chars
        reader = [KeptResult.tool(store, chars)] if store is not None and chars is not None else []
        return [*offered, *([Skill.tool(skills)] if skills else []), *reader]

    async def loaded(self, prompt: Prompt) -> Prompt:
        """Return ``prompt`` with the files it holds by URL loaded, each URL once, all together."""
        if self.load_file is None:
            return prompt
        links = {url: file for message in prompt.messages for url, file in message.links.items()}
        found = await asyncio.gather(*(self.load_file(file) for file in links.values()))
        files = dict(zip(links, found, strict=True))
        messages = [
            message.loaded(files) if message.links else message for message in prompt.messages
        ]
        return prompt.model_copy(update={"messages": messages})

    async def ask(self, prompt: Prompt) -> AsyncGenerator[Chunk]:
        """Stream the provider's reply to ``prompt``, checked and charged in the agent's ledger.

        The ledger is checked before the request and charged with what the reply cost once it
        ends, even when it breaks off. Files given by URL are loaded in between. In a durable
        run, this is the reply step on a worker.

        Args:
            prompt: What the model is sent.

        Raises:
            LimitError: The ledger refused the request.
            ValueError: The agent has a ledger and no price for its model, or no scopes to charge.
        """
        ledger = self.ledger
        if ledger is not None:
            if self.provider.price is None:
                raise ValueError(f"A ledger needs a price for {self.provider.model}")
            if not self.scopes:
                raise ValueError(f"A ledger needs scopes to charge, and {self.name} has none")
            await ledger.check(self.scopes)
        asked = await self.loaded(prompt)
        usage: Usage | None = None
        try:
            async with aclosing(self.provider.stream(asked)) as chunks:
                async for chunk in chunks:
                    usage = chunk.usage or usage
                    yield chunk
        finally:
            if ledger is not None and (cost := self.provider.charge(usage)) is not None:
                await ledger.charge(self.scopes, cost)

    async def use(self, tool: Tool, call: ToolCall) -> ToolResult:
        """Run ``tool`` for ``call``, and cut a result too long for the model.

        The limit is the tool's own ``result_chars``, else the agent's. With a store and the
        agent's ``result_chars``, a cut result is kept whole for ``read_result``. In a durable
        run, this is the tool step on a worker.
        """
        result = await tool.run(call)
        limit = tool.result_chars if tool.result_chars is not None else self.result_chars
        if limit is None:
            return result
        keeping = self.store if self.result_chars is not None else None
        return await KeptResult.cut(result, limit, keeping)

    @field_validator("output")
    @classmethod
    def a_schema(cls, output: type[T] | dict[str, Any]) -> type[T] | dict[str, Any]:
        """Refuse an output given as a JSON schema that is not one."""
        if isinstance(output, dict):
            AnswerSchema.check(output)
        return output

    @property
    def shape(self) -> dict[str, Any] | None:
        """The JSON schema the answer must match, the caller's to change: None for free text."""
        if isinstance(self.output, dict):
            return deepcopy(self.output)
        return PromptSchema.of(self.output) if self.output is not str else None

    @property
    def compacts_natively(self) -> bool:
        """Whether the provider compacts the conversation itself, at ``compact_at_tokens``."""
        return (
            self.compact_at_tokens is not None
            and Capability.COMPACTION in self.provider.capabilities
            and self.compact_at_tokens >= self.provider.compaction_floor
        )

    def prompt(self, run: Run[T], *, last: bool) -> Prompt:
        """Return the prompt for the run's next reply.

        It holds the briefing, the conversation from its latest summary on, the run's tools, the
        output's schema and the settings. In the last reply a run allows, the prompt ends with
        ``wrapping_up``, which the run does not keep, and the model may call no tools.
        """
        closing = [Message(role=Role.USER, parts=[Text(text=self.wrapping_up)])] if last else []
        return Prompt(
            messages=[*run.briefing, *run.window, *closing],
            tools=[tool.spec for tool in run.tools.values()],
            use_tools=not last,
            output=self.shape,
            compact_at_tokens=self.compact_at_tokens if self.compacts_natively else None,
            **dict(self.settings),
        )

    async def compact(self, run: Run[T]) -> None:
        """Sum the conversation up when it is past ``compact_at_tokens``, unless compacted natively.

        The model is asked with ``summarizing``, and its summary is added as a user message,
        opening with ``summarized``, that later prompts start from.
        """
        threshold = self.compact_at_tokens
        if threshold is None or self.compacts_natively or run.context_tokens < threshold:
            return
        asking = Message(role=Role.USER, parts=[Text(text=self.summarizing)])
        summing = Prompt(messages=[*run.briefing, *run.window, asking], **dict(self.settings))
        recap = Message(role=Role.ASSISTANT)
        async for chunk in run.reply(summing, joins=False):
            recap.absorb(chunk)
        if run.stopped:
            return
        notes: list[Part] = [Text(text=self.summarized + recap.text)]
        usage = self.provider.charge(recap.usage)
        await run.add(Message(role=Role.USER, parts=notes, usage=usage, summary=True))

    def limit(self, run: Run[T]) -> None:
        """Stop the run when its replies since its prompt are past either budget.

        Raises:
            LimitError: The run used more tokens than ``token_budget``, or cost more than
                ``cost_budget_usd``.
        """
        used = sum((message.usage for message in run.since_prompt if message.usage), Usage())
        if self.token_budget is not None and used.total > self.token_budget:
            raise LimitError(
                f"The run used {used.total} tokens, past its budget of {self.token_budget}",
                context={"budget": self.token_budget, "used": used.total},
            )
        spent = used.cost_usd or 0
        if self.cost_budget_usd is not None and spent > self.cost_budget_usd:
            raise LimitError(
                f"The run cost ${spent:.4f}, past its budget of ${self.cost_budget_usd:g}",
                context={"budget_usd": self.cost_budget_usd, "used_usd": spent},
            )

    @staticmethod
    def asking(prompt: Content) -> Message:
        """Return the message a run on ``prompt`` starts from."""
        return Message(role=Role.USER, parts=[*Message.parted(prompt)], starts_run=True)

    def answer(self, text: str) -> T:
        """Return ``text`` as the output: as it is for ``str``, else read as JSON that fits it.

        Raises:
            ValueError: The text does not fit the output.
        """
        if self.output is str:
            return cast("T", text)
        if isinstance(self.output, dict):
            return AnswerSchema.read(text, self.output)
        return TypeAdapter(self.output).validate_json(text)

    async def loop(self, run: Run[T], kernel: Kernel | None) -> AsyncGenerator[Part]:
        """Run the model until it answers, yielding what happens as it happens.

        A run with no prompt goes on from its history, with the turns it has used since its
        prompt counted. Each turn, the conversation is compacted first when it has grown too
        long, what was sent to the run joins it, and the model is asked for a reply, which
        streams as text and thinking parts holding just what each chunk added. A compaction the
        provider wrote is yielded once the reply is whole. A run past its budget stops. A reply's
        tool calls are yielded, then run, and their results yielded in the order of the calls. A
        reply without calls is the answer, validated as ``output``; one that does not fit goes
        back with the error. When something was sent to the run meanwhile, it goes on to another.
        Before the last reply ``max_turns`` allows, the model is told to answer.

        Args:
            run: The run to drive. Its prompt, each reply and each message of tool results are
                added as they complete, and its ``output`` is set at the end.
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
            run.opened(ctx),
        ):
            if run.prompt is not None:
                await run.add(Agent.asking(run.prompt))
            for turn in range(run.turns, self.max_turns):
                last = turn == self.max_turns - 1
                await self.compact(run)
                await run.receive()
                reply = Message(role=Role.ASSISTANT)
                async for chunk in run.reply(self.prompt(run, last=last)):
                    reply.absorb(chunk)
                    if (piece := reply.added(chunk)) is not None:
                        yield piece
                if run.stopped and reply.stop is None:
                    if not reply.text:
                        return
                    reply.cut_short()
                reply.usage = self.provider.charge(reply.usage)
                await run.add(reply)
                if reply.stop is StopReason.STOPPED:
                    return
                for part in reply.parts:
                    if reply.summary and isinstance(part, Compaction):
                        yield part
                self.limit(run)
                calls = [part for part in reply.parts if isinstance(part, ToolCall)]
                if reply.stop is StopReason.TOOL_CALLS and calls:
                    for call in calls:
                        yield call
                    for result in await run.execute(calls):
                        yield result
                    continue
                try:
                    answer = self.answer(run.text)
                except ValueError as error:
                    retry = Text(text=f"The answer does not fit the output schema. {error}")
                    await run.add(Message(role=Role.USER, parts=[retry]))
                    continue
                if last or not run.sent:
                    run.output, run.over = answer, True
                    return
            if self.output is not str:
                name = (
                    self.output.get("title", "the schema")
                    if isinstance(self.output, dict)
                    else self.output.__name__
                )
                raise OutputError(
                    f"No answer fit {name} within {self.max_turns} turns",
                    context={"output": name, "turns": self.max_turns},
                )
            run.output, run.over = self.answer(run.text), True
