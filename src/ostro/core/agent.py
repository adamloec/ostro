"""Agent — a model with its instructions and tools, and the runs that drive it to an answer."""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from contextlib import AsyncExitStack, aclosing, nullcontext
from copy import deepcopy
from functools import partial
from itertools import count
from typing import Annotated, Any, ClassVar, cast

from pydantic import BaseModel, Field, TypeAdapter, field_validator

from ostro.core.kernel import Kernel
from ostro.core.ledger import BaseLedger
from ostro.core.messages import (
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
from ostro.core.prompt import Prompt, Settings
from ostro.core.provider import BaseProvider
from ostro.core.run import Run
from ostro.core.server import BaseServer
from ostro.core.skills import Skill
from ostro.core.store import BaseStore
from ostro.core.tools import KeptResult, Tool
from ostro.lib.exceptions import LimitError, OutputError
from ostro.lib.schema import AnswerSchema, PromptSchema


class Task(BaseModel):
    """What an agent gives another agent among its tools to do."""

    task: str = Field(
        description="What to do, and everything needed to do it: nothing of this conversation is "
        "seen but this.",
    )


class Agent[T = str](BaseModel):
    """An agent: a provider and the model it asks for, instructions, tools, and the run loop.

    Attributes:
        summarizing: What the model is asked when the conversation is compacted and its provider
            does not do it itself.
        summarized: What that summary opens with, so the model reads it as its own notes.
        step_share: The share of ``compact_at_tokens`` from which the conversation is compacted
            when a step ends: from 80,000 tokens where the limit is 150,000.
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
    step_share: ClassVar[float] = 8 / 15
    wrapping_up: ClassVar[str] = (
        "This is your last reply in this run, and you can call no more tools. Answer now, "
        "with what you have found, and say what is left undone."
    )

    name: str = Field(
        default="agent",
        description="The agent's name, by which a durable run's workers find it again.",
    )
    description: str = Field(
        default="",
        description="What the agent does and when to ask it, for the model of an agent that has "
        "it among its tools.",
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
    max_turns: int | None = Field(
        default=50,
        description="The most replies one run asks for. Before the last, the model is told to "
        "answer, and may call no tools in it. None sets no limit, for a run a person watches.",
    )
    tools: list[Tool | BaseServer | Agent] = Field(
        default_factory=list,
        description="Tools for this agent's runs, offered alongside any a kernel's plugins offer: "
        "a tool, an MCP server, whose tools each run lists, or another agent, which the model "
        "gives a task by its name. A run opens a server that is not open and closes it when the "
        "run ends.",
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
        default_factory=lambda fields: fields["provider"].compact_at_tokens,
        description="The most tokens the conversation holds before it is compacted: summed up, "
        "so later prompts start from the summary and the user's own messages, word for word. "
        "From just over half of it, the conversation is compacted when a step ends, since "
        "nothing is half done then: when a new prompt comes, or the model calls step_done. Left "
        "unset, it is 150,000, or less for a model that charges more for a long prompt or reads "
        "less. None never compacts.",
    )
    step_tool: bool = Field(
        default=False,
        description="Give the model the step_done tool, to say when a piece of its work is "
        "done, so a long run is compacted there instead of in the middle of one. Models differ "
        "in how well they judge it, so try it on yours before you rely on it.",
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
        run = Run(self, prompt, list(history), session)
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
        run = Run(self, prompt, list(history), session)
        async with (
            nullcontext(kernel) if kernel else Kernel() as host,
            host.root.scope() as ctx,
            run.opened(ctx),
        ):
            run.session = None
            if prompt is not None:
                await run.add(Agent.asking(prompt))
            return self.prompt(run, last=run.turns + 1 == self.max_turns)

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

    async def toolbox(
        self, servers: AsyncExitStack, skills: Sequence[Skill], run: Run[Any] | None = None,
    ) -> list[Tool]:
        """Return the agent's own tools: each tool and agent, each MCP server's, and built-in ones.

        The skill reader comes with skills, ``read_result`` with a store and ``result_chars``,
        and ``step_done`` with ``step_tool``.

        Args:
            servers: Where each MCP server among the tools is opened, to close with it.
            skills: The skills the skill reader reads: none leaves it out.
            run: The run they are for. None lists them only, where no agent among them is run.
        """
        offered: list[Tool] = []
        for entry in self.tools:
            if isinstance(entry, BaseServer):
                await servers.enter_async_context(entry)
                offered.extend(await entry.tools())
            else:
                offered.append(entry.helper(run) if isinstance(entry, Agent) else entry)
        store, chars = self.store, self.result_chars
        reader = [KeptResult.tool(store, chars)] if store is not None and chars is not None else []
        steps = [Tool.of(Agent.step_done, None, reads_only=True)] if self.step_tool else []
        return [*offered, *([Skill.tool(skills)] if skills else []), *reader, *steps]

    def orchestrating(self, run: Run[Any]) -> dict[str, Tool]:
        """Return the agent's tools a durable ``run`` calls in its own code, by name.

        They are those that orchestrate, and the agents among its tools, whose own replies and
        tool calls are durable steps.
        """
        own = [
            entry.helper(run) if isinstance(entry, Agent) else entry
            for entry in self.tools
            if not isinstance(entry, BaseServer)
        ]
        return {tool.name: tool for tool in own if tool.orchestrates}

    def helper(self, caller: Run[Any] | None) -> Tool:
        """Return the tool that gives this agent a task of ``caller``'s.

        It is marked as only reading, since each call the agent makes is approved by itself.
        """
        work = partial(self.help, caller)
        return Tool(
            self.name, self.description, Task, work, reads_only=True, orchestrates=True,
        )

    async def help(self, caller: Run[Any], task: str) -> str:
        """Run this agent on a task of ``caller``'s, in its kernel, and return the answer.

        What it uses counts in the caller's run, and either's budget ends it.

        Raises:
            Exception: What failed the run: in a durable one, the cause its engine names.
        """
        agent = self.under(caller.agent)
        run = Run(agent, task, caller=caller)
        run.parts = agent.loop(run, caller.context.kernel)
        caller.helpers.append(run)
        try:
            async for _ in run:
                pass
        except Exception as error:
            raise getattr(error, "cause", None) or error from None
        return run.text

    def under(self, caller: Agent[Any]) -> Agent[T]:
        """Return this agent as ``caller`` runs it: on its ledger, when it has none of its own."""
        if self.ledger is not None or caller.ledger is None:
            return self
        return self.model_copy(update={"ledger": caller.ledger, "scopes": caller.scopes})

    @staticmethod
    async def step_done(
        finished: Annotated[str, Field(description="What you finished, in a few words.")],
    ) -> str:
        """Say that a piece of your work is finished and checked, before you start on the next.

        A long conversation is summed up at that point, so call it only when nothing is half
        done, such as after a fix whose tests pass.
        """
        return f"Noted: {finished}"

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

    async def ask(
        self,
        prompt: Prompt,
        stream: Callable[[Prompt], AsyncGenerator[Chunk]] | None = None,
    ) -> AsyncGenerator[Chunk]:
        """Stream the provider's reply to ``prompt``, checked and charged in the agent's ledger.

        The ledger is checked before the request and charged with what the reply cost once it
        ends, even when it breaks off. Files given by URL are loaded in between. In a durable
        run, this is the reply step on a worker.

        Args:
            prompt: What the model is sent.
            stream: What streams the reply, in place of the provider.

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
        beside: Usage | None = None
        try:
            async with aclosing((stream or self.provider.stream)(asked)) as chunks:
                async for chunk in chunks:
                    usage, beside = chunk.usage or usage, chunk.beside or beside
                    yield chunk
        finally:
            used = [spent for spent in (self.provider.charge(usage), beside) if spent]
            if ledger is not None and used:
                await ledger.charge(self.scopes, sum(used, Usage()))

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

    @field_validator("tools")
    @classmethod
    def askable(cls, tools: list[Tool | BaseServer | Agent]) -> list[Tool | BaseServer | Agent]:
        """Refuse an agent among the tools that a model could not call, or know when to."""
        for entry in tools:
            if isinstance(entry, Agent) and not (
                entry.description and re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", entry.name)
            ):
                raise ValueError(
                    f"The agent {entry.name!r} is given as a tool: it needs a description, and a "
                    "name of up to 64 letters, digits, _ and -",
                )
        return tools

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
            **dict(self.settings),
        )

    async def compact(self, run: Run[T], *, step_ended: bool) -> Compaction | None:
        """Sum the conversation up when it is long enough, and return the summary if so.

        It is at ``compact_at_tokens``, or at ``step_share`` of it when a step has just ended.
        The request repeats the last one's prompt, so it is read from the cache. A provider that
        ``compacts`` writes the summary itself; any other model is asked with ``summarizing``.
        The summary is added as a user message, with the user's own messages after it in at most
        an eighth of ``compact_at_tokens``, at four characters a token. When none comes back,
        such as when the model refuses, the run goes on with the conversation whole.
        """
        limit = self.compact_at_tokens
        if limit is None or run.context_tokens < limit * (self.step_share if step_ended else 1):
            return None
        native = self.provider.compacts
        asking = Message(role=Role.USER, parts=[Text(text=self.summarizing)])
        prompt = Prompt(
            messages=[*run.briefing, *run.window, *([] if native else [asking])],
            tools=[tool.spec for tool in run.tools.values()],
            use_tools=native,
            summarize=native,
            **{**dict(self.settings), "max_tokens": None, "stop_sequences": []},
        )
        recap = Message(role=Role.ASSISTANT)
        async for chunk in run.reply(prompt, joins=False):
            recap.absorb(chunk)
        noted = next((part for part in recap.parts if isinstance(part, Compaction)), None)
        if noted is None and recap.text:
            noted = Compaction(text=self.summarized + recap.text)
        if noted is None or run.stopped:
            return None
        parts: list[Part] = [noted, *run.said(limit // 2)]
        usage = self.provider.charge(recap.usage)
        await run.add(Message(role=Role.USER, parts=parts, usage=usage, summary=True))
        return noted

    def limit(self, run: Run[T]) -> None:
        """Stop the run when what it used since its prompt is past either budget, or its caller's.

        Raises:
            LimitError: The run used more tokens than ``token_budget``, or cost more than
                ``cost_budget_usd``.
        """
        used = run.used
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
        if run.caller is not None:
            run.caller.agent.limit(run.caller)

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

        A run with no prompt goes on from its history, with the turns it has used since its prompt
        counted. Calls the history leaves without a result are answered first. Each turn, the
        conversation is compacted first when it has grown too long, ahead of a new prompt so the
        model reads that whole, and the summary is yielded. What was sent to the run joins the
        conversation, and the model is asked for a reply, which streams as text and thinking parts
        holding just what each chunk added. A run past its budget stops. A reply's tool calls are
        yielded, then run, and their results yielded in the order of the calls. A reply without
        calls is the answer, validated as ``output``; one that does not fit goes back with the
        error. When something was sent to the run meanwhile, it goes on to another. Before the last
        reply ``max_turns`` allows, the model is told to answer.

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
            for lost in await run.answer_lost():
                yield lost
            asked = run.prompt
            first = run.turns if asked is None else 0
            for turn in count(first) if self.max_turns is None else range(first, self.max_turns):
                last = turn + 1 == self.max_turns
                step_ended = asked is not None or run.step_ended
                if (noted := await self.compact(run, step_ended=step_ended)) is not None:
                    yield noted
                if asked is not None:
                    await run.add(Agent.asking(asked))
                    asked = None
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
                self.limit(run)
                calls = [part for part in reply.parts if isinstance(part, ToolCall)]
                if reply.stop is StopReason.TOOL_CALLS and calls:
                    for call in calls:
                        yield call
                    for result in await run.execute(calls):
                        yield result
                    if not run.stopped:
                        self.limit(run)
                    continue
                try:
                    answer = self.answer(run.text)
                except ValueError as error:
                    retry = Text(text=f"The answer does not fit the output schema. {error}")
                    await run.add(Message(role=Role.USER, parts=[retry], automatic=True))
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
