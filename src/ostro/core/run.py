"""Run — one run of an agent: its conversation, and the steps its replies and tool calls take."""

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack, aclosing, asynccontextmanager
from dataclasses import dataclass, field
from itertools import groupby
from typing import TYPE_CHECKING, ClassVar

from ostro.core.durability import BaseDurability, Offer
from ostro.core.events import (
    ContextRead,
    KeepMessages,
    RunEnded,
    RunTool,
    StartRun,
    StreamReply,
    ToolCallEnded,
)
from ostro.core.kernel import Context
from ostro.core.messages import (
    Chunk,
    Content,
    Message,
    Part,
    Role,
    Text,
    ToolCall,
    ToolResult,
    Usage,
)
from ostro.core.prompt import Prompt
from ostro.core.skills import Skill
from ostro.core.tools import Tool
from ostro.lib.exceptions import ServiceUnavailableError

if TYPE_CHECKING:
    from ostro.core.agent import Agent


@dataclass
class Run[T]:
    """One run of an agent: what it was asked and given, what it added, and its answer.

    A run from ``Agent.stream`` goes as you iterate it. It yields each piece of text and
    reasoning as the model writes it, each tool call as the model makes it, each tool result as
    the tool returns, and each summary of the conversation once it is written. ``added`` grows as
    it goes, and the run is done when the iteration ends.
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
        added: The prompt, each reply, and after a reply that called tools, their results. A
            summary stands where the conversation was summed up, which may be before the prompt.
        instructions: What the run's model is told to work by, each a part of its system prompt,
            once the run has listed them.
        skills: The skills the run's model may read, once the run has listed them.
        tools: The tools the run offers, by name, once it has listed them.
        servers: Where the agent's MCP servers are opened, to close when the run ends.
        kept: How many messages the session's store holds.
        durability: The kernel's durability, in a durable run.
        offer: What a worker gave a durable run to start from.
        context: The kernel scope the run happens in, once it is open.
        answers: What streams the model's replies, once the provider is open for the run.
        parts: What the run yields as it goes.
        output: The final answer as the agent's output type, set when the run is done. A run
            stopped before its answer has none.
        stopped: Whether ``stop`` was called.
        sent: What ``send`` gave the run that has not joined the conversation yet.
        over: Whether the run takes no more messages: it has its answer, was stopped, or failed.
        scopes: What the run is waiting for now, for ``stop`` to end.
        unfinished: What the model reads as the result of a tool call the run was stopped in.
        wrote: What opens each of the user's own messages where a summary puts it back.
        cut_short: What ends one that was too long to put back whole.

    Raises:
        ValueError: It has a session but its agent has no store, or both a session and a
            history, or neither and no prompt, or its agent has a cost budget and no price for
            its model.
    """

    unfinished: ClassVar[str] = "The run was stopped before this call finished."
    wrote: ClassVar[str] = "\n\nEarlier, the user wrote:\n\n"
    cut_short: ClassVar[str] = "\n\n[Cut here. The summary covers the rest.]"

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
    answers: Callable[[Prompt], AsyncGenerator[Chunk]] | None = field(default=None, repr=False)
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

        It finds the kernel's durability, opens the agent's provider for the run unless the run is
        durable, and starts the run through ``StartRun``. Once the run is over, however it ends,
        what was sent to it joins the conversation, what its session's store lacks is kept, its
        servers and its provider are closed, and ``RunEnded`` is emitted.
        """
        self.context = ctx
        try:
            self.durability = ctx.get(BaseDurability)
        except ServiceUnavailableError:
            self.durability = None
        failure: BaseException | None = None
        try:
            async with self.servers:
                if self.durability is None:
                    opening = self.agent.provider.opened(self)
                    self.answers = await self.servers.enter_async_context(opening)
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
        before a reply that joins the conversation.

        Args:
            prompt: What the model is sent.
            joins: Whether the caller adds the reply to the conversation as it comes. One that
                sums the conversation up does not join it: the summary made of it does.
        """
        if self.stopped:
            return
        if self.durability and joins:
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
        ``ToolCallEnded`` is emitted once the result is final.
        """
        said = Text(text=self.unfinished)
        result = unfinished = ToolResult(call_id=call.id, content=[said], is_error=True)
        if not self.stopped:
            event = RunTool(call, self.tools.get(call.name), self)
            core = self.durability.execute if self.durability else RunTool.execute
            result = await self.unless_stopped(self.context.call(event, core), unfinished)
        await self.context.emit(ToolCallEnded(call, result, self))
        return result

    def ask(self, prompt: Prompt) -> AsyncGenerator[Chunk]:
        """Stream the model's reply to ``prompt``: the core of ``StreamReply``.

        An agent whose model is asked another way, such as one with a program of its own,
        overrides it, and ``use``.
        """
        return self.agent.ask(prompt, self.answers)

    async def use(self, tool: Tool, call: ToolCall) -> ToolResult:
        """Run ``tool`` for ``call``: the core of ``RunTool``."""
        return await self.agent.use(tool, call)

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
        after its latest prompt too. A summary written just before the prompt, to make room for
        it, counts with it. A history that marks no prompt adds nothing to it.
        """
        conversation = self.messages
        starts = [index for index, message in enumerate(conversation) if message.starts_run]
        if not starts:
            return self.added
        start = starts[-1]
        return conversation[start - 1 if start and conversation[start - 1].summary else start :]

    @property
    def step_ended(self) -> bool:
        """Whether the model's latest reply said, with ``step_done``, that a step is done."""
        return any(
            isinstance(part, ToolCall) and part.name == self.agent.step_done.__name__
            for message in self.messages[-2:]
            for part in message.parts
        )

    def said(self, room: int) -> list[Text]:
        """Return the user's own messages in ``window``, for a summary of it to put back.

        They are word for word, oldest first, those an earlier summary put back included. When
        they hold more than ``room`` characters in all, the longest are cut to their start until
        they fit, so a long paste goes before a short rule does. Files are left to the summary.
        """
        said: list[Text] = []
        for message in self.window:
            if message.summary:
                said.extend(part for part in message.parts if isinstance(part, Text))
            elif message.starts_run and message.text:
                said.append(Text(text=self.wrote + message.text))
        most = room
        while sum(min(len(part.text), most) for part in said) > room:
            most //= 2
        return [
            part if len(part.text) <= most else Text(text=part.text[:most] + self.cut_short)
            for part in said
        ]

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

        It is the latest reply's prompt and answer, or with no reply since a summary, the
        summary's length. Tool results added after the latest reply are not counted yet.
        """
        for message in reversed(self.window):
            if message.role is Role.ASSISTANT and message.usage:
                return message.usage.total
            if message.summary and message.usage:
                return message.usage.output_tokens
        return 0
