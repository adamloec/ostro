"""Temporal — durable runs: each model reply and tool call is an activity of the run's workflow.

In the workflow, load ``Temporal`` into the kernel the run runs in:

    @workflow.defn
    class Forecast:
        @workflow.run
        async def run(self, prompt: str) -> str:
            async with Kernel() as kernel:
                await kernel.load(Temporal())
                run = await weather.run(prompt, kernel=kernel)
            return run.text

Give the client ``OstroPlugin``, which registers the activities on every worker made from it,
and tells each activity which agent to use, and which plugins that do I/O to load, if any:

    plugin = OstroPlugin(
        agent=lambda name, given: coder,
        plugins=lambda name, given: [LocalWorkspace(root=given["repo"]), Coding()],
    )
    client = await Client.connect("localhost:7233", plugins=[plugin])

A worker is another process, so it is told what a run is for: ``Temporal(given={"repo": repo})``
in the workflow reaches both functions as ``given``.

Needs the ``ostro[temporal]`` extra.
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from dataclasses import replace
from datetime import timedelta
from typing import Any, ClassVar, Self

import jsonschema
import referencing
from pydantic import BaseModel, Field, PrivateAttr, TypeAdapter
from temporalio import activity, workflow
from temporalio.common import RetryPolicy
from temporalio.contrib.pydantic import PydanticPayloadConverter
from temporalio.converter import DataConverter
from temporalio.exceptions import ActivityError, ApplicationError, is_cancelled_exception
from temporalio.plugin import SimplePlugin
from temporalio.worker import Worker, WorkerConfig, WorkflowRunner
from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner, SandboxRestrictions

from ostro.core.agent import Agent
from ostro.core.durability import BaseDurability, Offer
from ostro.core.events import (
    ContextRead,
    KeepMessages,
    ListInstructions,
    ListSkills,
    ListTools,
    RunTool,
    StreamReply,
)
from ostro.core.kernel import BasePlugin, Context, Kernel
from ostro.core.messages import Chunk, Message, Role, StopReason, ToolCall, ToolResult
from ostro.core.program import BaseProgram
from ostro.core.prompt import Prompt, ToolSpec
from ostro.core.run import Run
from ostro.core.store import BaseStore
from ostro.core.tools import Tool
from ostro.lib.exceptions import ConflictError, GitError, LimitError, ProviderError
from ostro.plugins.durability.git import GitProject


class Step(BaseModel):
    """What every activity is given: the agent to find on the worker, and what to make it from."""

    agents: list[str] = Field(
        description="The name of the agent the step is for, after those of the agents that have "
        "it among their tools, the first to be asked first.",
    )
    given: Any = Field(default=None, description="What the workflow gave its workers.")


class ReplyStep(Step):
    """What a reply activity is given: what the agent's model is sent, and what to keep first.

    In a run with a session, it carries only what the agent's store does not hold: a message the
    store holds goes as its place in the session, and a tool as its name. So a step stays as
    small as what is new, however long the conversation is. Without one, everything goes whole.
    """

    prompt: Prompt = Field(description="What the model is sent, but for its messages and tools.")
    messages: list[int | Message] = Field(
        description="The prompt's messages, each its place in the session or the message.",
    )
    tools: list[str | ToolSpec] = Field(
        description="The prompt's tools, each its name among those kept or the tool.",
    )
    context_tokens: int = Field(
        description="About how many tokens the prompt starts from, as the run counts.",
    )
    session: str | None = Field(description="The run's session.")
    tools_handle: str = Field(description="What the store keeps the run's tools under.")
    unkept: list[Message] = Field(description="The session's messages to keep before the request.")
    at: int = Field(description="The place in the session the first of them goes.")
    joins: bool = Field(description="Whether the reply joins the session, after them.")

    @classmethod
    def asking(cls, event: StreamReply, given: Any) -> Self:
        """Return the step that asks for ``event``'s reply, with what the workflow gave."""
        run, prompt = event.run, event.prompt
        places: dict[int, int] = {}
        offered: dict[str, ToolSpec] = {}
        if run.session is not None:
            places = {id(message): at for at, message in enumerate(run.messages, run.start)}
            offered = {spec.name: spec for spec in run.offer.tools}
        return cls(
            agents=[agent.name for agent in run.agents],
            given=given,
            prompt=prompt.model_copy(update={"messages": [], "tools": []}),
            messages=[places.get(id(message), message) for message in prompt.messages],
            tools=[
                spec.name if offered.get(spec.name) == spec else spec for spec in prompt.tools
            ],
            context_tokens=run.context_tokens,
            session=run.session,
            tools_handle=run.offer.tools_handle,
            unkept=run.unkept,
            at=run.kept,
            joins=event.joins,
        )

    def whole(self, conversation: Sequence[Message], tools: Mapping[str, ToolSpec]) -> Prompt:
        """Return the prompt, with what the step names found in the session and its tools."""
        return self.prompt.model_copy(
            update={
                "messages": [
                    conversation[entry] if isinstance(entry, int) else entry
                    for entry in self.messages
                ],
                "tools": [
                    tools[entry] if isinstance(entry, str) else entry for entry in self.tools
                ],
            },
        )


class ToolStep(Step):
    """What a tool activity is given: the call to run with the agent's tool."""

    call: ToolCall = Field(description="The model's call.")


class OfferStep(Step):
    """What an offer activity is given: the session the run goes on with, when it has one."""

    session: str | None = Field(default=None, description="The run's session.")


class KeepStep(Step):
    """What an append activity is given: the session, and the messages to keep in it."""

    session: str = Field(description="The run's session.")
    messages: list[Message] = Field(description="The messages to keep.")
    at: int = Field(description="The place in the session the first of them goes.")


class HostStep(Step):
    """What a host activity is given: the queue to take steps from, and the project to hold."""

    queue: str = Field(description="The task queue of the steps the worker is to take.")
    project: str | None = Field(
        default=None, description="The name the project's files are kept under, if it holds one.",
    )


class HostedProgram(BaseProgram):
    """Stands in a workflow for its run's program, which one worker holds for as long as it goes.

    An ``ostro.host`` activity has that worker take steps from a task queue of the run's own. The
    program's replies, the calls to its own tools and every result it is given are steps on that
    queue. When the worker is lost, Temporal has another take the queue over, and the steps that
    were lost with it are tried again there, by a program that goes on from the conversation.

    A call the program makes outside its reply comes as a signal named after the queue.
    """

    def __init__(self, run: Run[Any], own: BaseProgram, engine: Temporal) -> None:
        """Have a worker host the run's program.

        Args:
            run: The run it answers.
            own: The program as the workflow's own agent has it, never started, for its tools.
            engine: What makes the run durable.
        """
        self.run, self.own, self.engine = run, own, engine
        self.queue = f"ostro-{workflow.uuid4()}"
        self.performing: set[asyncio.Task[None]] = set()
        self.failed: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        workflow.set_signal_handler(self.queue, self.called)
        self.host = engine.hosting(run, self.queue)

    async def step[S, R](
        self, method: Callable[[OstroPlugin, S], Awaitable[R]], given: S, **options: Any,
    ) -> R:
        """Run an activity on the program's worker, unless a call it made by itself fails.

        Raises:
            Exception: What failed that call, as it fails the run.
        """
        return await self.engine.step(
            method, given, queue=self.queue, failing=[self.failed], **options,
        )

    def called(self, call: ToolCall) -> None:
        """Have the run perform a call the program made outside its reply."""
        task = asyncio.create_task(self.perform(call))
        self.performing.add(task)
        task.add_done_callback(self.performing.discard)

    async def perform(self, call: ToolCall) -> None:
        """Perform the call, or note what failed it for the step the run waits on."""
        try:
            await self.run.perform(call)
        except Exception as error:
            if not self.failed.done():
                self.failed.set_exception(error)
                self.failed.exception()

    async def stream(self, prompt: Prompt) -> AsyncGenerator[Chunk]:
        """Refuse: a durable reply comes whole, from ``Temporal.reply``.

        Raises:
            RuntimeError: Always.
        """
        raise RuntimeError("This program runs on a worker, and replies in a durable step")
        yield

    def tool(self, name: str) -> Tool | None:
        """Return the program's own tool ``name``, for what the run's plugins ask of it."""
        return self.own.tool(name)

    async def settle(self, result: ToolResult) -> None:
        """Give the program the final result of a call, in an ``ostro.settle`` activity."""
        await self.step(OstroPlugin.settle, result, start_to_close_timeout=timedelta(minutes=1))

    async def close(self) -> None:
        """End the host, which stops the program, and the calls the program made by itself."""
        workflow.set_signal_handler(self.queue, None)
        going = [self.host, *self.performing]
        for task in going:
            task.cancel()
        await asyncio.gather(*going, return_exceptions=True)


class Temporal(BaseDurability):
    """Runs each step of a run in a Temporal workflow as an activity.

    A run starts from an ``ostro.offer`` activity, which lists what it offers and loads its
    session. A reply is an ``ostro.reply`` activity, which keeps the session too, and a tool call
    an ``ostro.tool`` one. A run that ends with messages no reply followed, such as one handed
    off, keeps them in an ``ostro.append`` one. A call to a tool nobody offers needs no
    activity, and comes back as the usual error. A tool that orchestrates runs in the workflow,
    uncut, where it can start a child workflow, such as one that runs another agent.

    When the provider runs a program, such as Claude Code, one worker holds it until the run
    ends, and its replies and the calls to its own tools run there: see ``HostedProgram``.

    With a ``project``, one worker takes every step of a run, so all of them, its helpers' too, work
    on the same files. When it is lost, another sets the project up as it was last kept, and goes
    on.

    Attributes:
        lasting: How long a host, and a call it holds, may take: as long as the run goes. Its
            heartbeat says when it is lost, and a program limits its own tools.
    """

    provides: ClassVar[tuple[type, ...]] = (BaseDurability,)
    lasting: ClassVar[timedelta] = timedelta(days=3650)

    given: Any = Field(
        default=None,
        description="What the workers need to know to make the agent and its plugins, such as "
        "the user or the repository: anything JSON can hold, pydantic models and dataclasses "
        "among it. Each step carries it to the functions ``OstroPlugin`` was given. It joins "
        "the workflow's history, so it holds no secret.",
    )
    project: str | None = Field(
        default=None,
        description="The name the files of a run's project are kept under, such as its session's: "
        "a run given the name of an earlier one goes on with its files. The project itself is "
        "what ``OstroPlugin(project=...)`` returns on the worker. One run at a time works in it, "
        "with the agents among its tools. None keeps no files.",
    )
    reply_seconds: float = Field(default=600, description="How long one reply may take.")
    tool_seconds: float = Field(default=300, description="How long one tool call may take.")
    heartbeat_seconds: float = Field(
        default=60,
        description="How long a reply or a tool call may go without word from its worker before "
        "Temporal counts it as lost. A worker sends word every second, unless its event loop "
        "is held up, and that is also how a stopped run reaches it.",
    )
    attempts: int = Field(
        default=3,
        description="How many times Temporal tries a failing step. A provider's own retries "
        "happen within each attempt.",
    )
    continue_as_new: Callable[[Run[Any]], Awaitable[None]] | None = Field(
        default=None,
        description="Called with the run before each reply, in the workflow, to continue the "
        "workflow as new when it should, such as when Temporal suggests it. The new workflow "
        "run goes on from the run's session with no prompt, so a run needs a session to set it.",
    )

    _host: workflow.ActivityHandle[None] | None = PrivateAttr(default=None)
    _queue: str | None = PrivateAttr(default=None)

    def hosting(
        self, run: Run[Any], queue: str, project: str | None = None,
    ) -> workflow.ActivityHandle[None]:
        """Have a worker take the steps on ``queue``, until the activity returned is cancelled.

        It is the worker that holds the run's project, when one does.
        """
        step = HostStep(
            agents=[agent.name for agent in run.agents],
            given=self.given,
            queue=queue,
            project=project,
        )
        return workflow.start_activity_method(
            OstroPlugin.host,
            step,
            task_queue=self._queue,
            start_to_close_timeout=self.lasting,
            heartbeat_timeout=timedelta(seconds=self.heartbeat_seconds),
            retry_policy=RetryPolicy(backoff_coefficient=1),
            cancellation_type=(
                workflow.ActivityCancellationType.TRY_CANCEL if project is None
                else workflow.ActivityCancellationType.WAIT_CANCELLATION_COMPLETED
            ),
        )

    async def step[S, R](
        self,
        method: Callable[[OstroPlugin, S], Awaitable[R]],
        given: S,
        *,
        queue: str | None = None,
        failing: Sequence[asyncio.Future[Any]] = (),
        **options: Any,
    ) -> R:
        """Run an activity on ``queue``, or where the run's project is, or on any worker.

        Raises:
            Exception: What the activity raised, or one of ``failing``, or what kept a worker from
                setting the project up.
        """
        watched = [*failing, *([self._host] if self._host is not None else [])]
        options.setdefault("retry_policy", RetryPolicy(maximum_attempts=self.attempts))
        doing = asyncio.create_task(workflow.execute_activity_method(
            method, given, task_queue=queue or self._queue, **options,
        ))
        try:
            await workflow.wait([doing, *watched], return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            doing.cancel()
            return await doing
        if not doing.done():
            doing.cancel()
            return next(one for one in watched if one.done()).result()
        return doing.result()

    async def release(self) -> None:
        """End the host of the run's project."""
        host, self._host, self._queue = self._host, None, None
        if host is not None:
            host.cancel()
            await asyncio.gather(host, return_exceptions=True)

    async def reply(self, event: StreamReply) -> Message:
        """Ask for the reply in an ``ostro.reply`` activity.

        Raises:
            ActivityError: The reply failed. Its cause is an ``ApplicationError`` of type
                ``ProviderError`` when the provider refused it, ``LimitError`` when the
                agent's ledger did, or ``ConflictError`` when another run wrote to the session.
                None of them is tried again.
            CancelledError: The step was cancelled before it kept a reply, or the workflow was.
        """
        program = event.run.program
        hosted = isinstance(program, HostedProgram)
        with Temporal.cancelling():
            reply = await (program.step if hosted else self.step)(
                OstroPlugin.reply,
                ReplyStep.asking(event, self.given),
                start_to_close_timeout=timedelta(seconds=self.reply_seconds),
                heartbeat_timeout=timedelta(seconds=self.heartbeat_seconds),
                cancellation_type=workflow.ActivityCancellationType.WAIT_CANCELLATION_COMPLETED,
            )
        if reply.stop is StopReason.STOPPED and not event.run.stopped:
            raise asyncio.CancelledError
        return reply

    @staticmethod
    @contextmanager
    def cancelling() -> Generator[None]:
        """Have a cancelled step end as anything cancelled does, rather than as one that failed.

        Raises:
            CancelledError: The step was cancelled.
        """
        try:
            yield
        except ActivityError as error:
            if is_cancelled_exception(error):
                raise asyncio.CancelledError from error
            raise

    async def execute(self, event: RunTool) -> ToolResult:
        """Run the call in an ``ostro.tool`` activity, or a tool that orchestrates here, uncut.

        A call to a tool of the run's program is an ``ostro.use`` activity, where the program is.
        """
        if event.tool is None:
            return await RunTool.execute(event)
        if event.tool.orchestrates:
            return await event.tool.run(event.call)
        step = ToolStep(
            agents=[agent.name for agent in event.run.agents], given=self.given, call=event.call,
        )
        program = event.run.program
        with Temporal.cancelling():
            if isinstance(program, HostedProgram) and event.tool.name not in event.run.tools:
                return await program.step(
                    OstroPlugin.use,
                    step,
                    start_to_close_timeout=self.lasting,
                    heartbeat_timeout=timedelta(seconds=self.heartbeat_seconds),
                )
            return await self.step(
                OstroPlugin.tool,
                step,
                start_to_close_timeout=timedelta(seconds=self.tool_seconds),
                heartbeat_timeout=timedelta(seconds=self.heartbeat_seconds),
            )

    async def offer(self, run: Run[Any]) -> Offer:
        """List what a worker offers the run, with its session, in an ``ostro.offer`` activity."""
        return await self.step(
            OstroPlugin.offer,
            OfferStep(
                agents=[agent.name for agent in run.agents],
                given=self.given,
                session=run.session,
            ),
            start_to_close_timeout=timedelta(seconds=self.tool_seconds),
        )

    async def append(self, event: KeepMessages) -> None:
        """Keep the messages in an ``ostro.append`` activity."""
        run = event.run
        step = KeepStep(
            agents=[agent.name for agent in run.agents],
            given=self.given,
            session=run.session or "",
            messages=event.messages,
            at=event.at,
        )
        await self.step(
            OstroPlugin.append,
            step,
            start_to_close_timeout=timedelta(seconds=self.tool_seconds),
        )

    def program(self, run: Run[Any]) -> BaseProgram | None:
        """Return what stands for the run's program, which a worker holds, if it has one.

        A worker is first had to hold the run's project, unless its caller's does.

        Raises:
            ValueError: Another run works in the project.
        """
        if self.project is not None and run.caller is None:
            if self._host is not None:
                raise ValueError(f"A run already works in the project {self.project}")
            queue = f"ostro-{workflow.uuid4()}"
            self._host = self.hosting(run, queue, self.project)
            self._queue = queue
            run.servers.push_async_callback(self.release)
        own = run.agent.provider.program(run.perform)
        return own and HostedProgram(run, own, self)

    async def hand_off(self, run: Run[Any]) -> None:
        """Call ``continue_as_new`` with the run, when set.

        Raises:
            ValueError: It is set and the run has no session to go on from.
        """
        if self.continue_as_new is None:
            return
        if run.session is None:
            raise ValueError("A run that continues as new needs a session to go on from")
        await self.continue_as_new(run)

    @property
    def replaying(self) -> bool:
        """Whether the workflow is replaying its history."""
        return workflow.unsafe.is_replaying()

    def now(self) -> float:
        """Return the workflow's time, which its history fixes."""
        return workflow.time()


class OstroPlugin(SimplePlugin):
    """The worker's side of durable runs, given to the Temporal client.

    It registers the activities, converts what they take and return with pydantic, and passes
    Ostro and what it runs on through the workflow sandbox. The client's own encryption, and its
    storage for payloads too large for Temporal, stay in use. An activity finds the agent again on
    the worker, by its name and what the workflow gave, and uses its provider, its store and its
    own tools, opening its MCP servers for the step. The provider found there holds its API key,
    which never enters a workflow's history, and its ledger and store, which keep their
    connections out of it too.

    Plugins that do I/O, such as a workspace and the coding harness, load here rather than in
    the workflow's kernel: the listing and tool steps each open a kernel with them, closed when
    the step ends. A step can run on any worker, so such a plugin keeps nothing between steps,
    and what the workflow gave says where what it acts on lives.

    A worker that hosts a run's program or its project holds it until the run ends, which takes one
    of the places the worker has for activities.
    """

    def __init__(
        self,
        *,
        agent: Callable[[str, Any], Agent[Any] | Awaitable[Agent[Any]]],
        plugins: Callable[[str, Any], Sequence[BasePlugin] | Awaitable[Sequence[BasePlugin]]]
        | None = None,
        project: Callable[[Any], GitProject] | None = None,
        given_type: Any = None,
        publish: Callable[[Chunk | ToolCall | ToolResult | ContextRead, Any], Awaitable[None]]
        | None = None,
    ) -> None:
        """Set up the activities.

        Args:
            agent: Returns the agent a step names, from its name and the workflow's
                ``Temporal(given=...)``: an agent defined once, or one made for the run, whose
                tools hold its user and credentials. An agent among another's tools is found
                there, and not asked for here.
            plugins: Returns the plugins a listing or tool step loads, from the agent's name and
                what the workflow gave: new ones each time, since a plugin loads into one
                kernel. Their tools, skills and instructions join what the run offers. None
                loads none.
            project: Returns the project a run works in on this worker, from what the workflow
                gave, for a workflow whose ``Temporal`` names a ``project``. The agent and the
                plugins work in the same folder.
            given_type: The type what the workflow gave validates as on the worker. None leaves
                it as it arrives, decoded from JSON.
            publish: Called with what a run shows live, and what the workflow gave: a
                ``ContextRead`` before each reply, each chunk of the reply as it streams, and
                each tool call before it runs and its result after. A step Temporal tries again
                publishes again. The run itself gets each part whole.
        """
        self._agent = agent
        self._plugins = plugins
        self._given = TypeAdapter(given_type) if given_type is not None else None
        self._publish = publish
        self._project = project
        self._projects: dict[str, GitProject] = {}
        self._programs: dict[str, BaseProgram] = {}
        super().__init__(
            "ostro",
            data_converter=OstroPlugin.converting,
            activities=[
                self.reply, self.tool, self.offer, self.append, self.host, self.use, self.settle,
            ],
            workflow_runner=OstroPlugin.passing,
        )

    def configure_worker(self, config: WorkerConfig) -> WorkerConfig:
        """Have the worker pass heartbeats on at least every two seconds.

        A step hears that its run was stopped only when a heartbeat is passed on.
        """
        config = super().configure_worker(config)
        given = config.get("max_heartbeat_throttle_interval", timedelta.max)
        config["max_heartbeat_throttle_interval"] = min(given, timedelta(seconds=2))
        return config

    @staticmethod
    def converting(given: DataConverter | None) -> DataConverter:
        """Return the client's data converter, set to convert with pydantic and else unchanged."""
        kept = given or DataConverter.default
        if issubclass(kept.payload_converter_class, PydanticPayloadConverter):
            return kept
        return replace(kept, payload_converter_class=PydanticPayloadConverter)

    @staticmethod
    def passing(runner: WorkflowRunner | None) -> WorkflowRunner:
        """Return the worker's sandboxed runner, passing Ostro and what it runs on through.

        ``jsonschema`` loads here, with the worker: the sandbox stops it from loading later.
        """
        if runner is not None and not isinstance(runner, SandboxedWorkflowRunner):
            return runner
        restrictions = runner.restrictions if runner else SandboxRestrictions.default
        return SandboxedWorkflowRunner(
            restrictions=restrictions.with_passthrough_modules(
                "ostro", "httpx2", jsonschema.__name__, referencing.__name__,
            ),
        )

    def typed(self, given: Any) -> Any:
        """Return what the workflow gave as ``given_type``, when there is one."""
        return self._given.validate_python(given) if self._given is not None else given

    async def found(self, step: Step) -> tuple[Agent[Any], Any]:
        """Return the agent ``step`` is for, and what the workflow gave, typed.

        An agent among another's tools is found there.

        Raises:
            ApplicationError: The other agent has none of that name on this worker. It is not
                tried again.
        """
        typed = self.typed(step.given)
        made = self._agent(step.agents[0], typed)
        agent = await made if inspect.isawaitable(made) else made
        for name in step.agents[1:]:
            own = {entry.name: entry for entry in agent.tools if isinstance(entry, Agent)}
            if name not in own:
                raise ApplicationError(
                    f"{agent.name} has no agent named {name} on this worker", non_retryable=True,
                )
            agent = own[name].under(agent)
        return agent, typed

    @staticmethod
    def store(agent: Agent[Any]) -> BaseStore:
        """Return the store ``agent`` keeps sessions in.

        Raises:
            ApplicationError: The agent on the worker has none. It is not tried again.
        """
        if agent.store is None:
            raise ApplicationError(
                f"{agent.name} has no store on this worker", non_retryable=True,
            )
        return agent.store

    @staticmethod
    @asynccontextmanager
    async def working() -> AsyncGenerator[None]:
        """Heartbeat every second while a step works, and fail it at once on what is refused.

        Raises:
            ApplicationError: The provider refused a request as it stands, a ledger refused it,
                another run wrote to the session, or git failed. Its type is the refusal's name,
                and Temporal does not try the step again.
        """

        async def beat() -> None:
            while True:
                activity.heartbeat()
                await asyncio.sleep(1)

        beats = asyncio.create_task(beat())
        try:
            yield
        except (ConflictError, GitError, LimitError, ProviderError) as error:
            if isinstance(error, ProviderError) and error.retryable:
                raise
            raise ApplicationError(
                error.message, error.context, type=type(error).__name__, non_retryable=True,
            ) from error
        finally:
            beats.cancel()

    def shown(self, step: Step, given: Any) -> Callable[[Any], Awaitable[None]] | None:
        """Return what publishes ``step``'s parts, if any does.

        None does for an agent among another's tools, whose parts the run does not yield either.
        """
        publish = self._publish
        if publish is None or len(step.agents) > 1:
            return None
        return lambda part: publish(part, given)

    async def ask(self, agent: Agent[Any], prompt: Prompt, step: ReplyStep, given: Any) -> Message:
        """Return the model's reply to ``prompt``, publishing each chunk, cut short when stopped.

        A ``ContextRead`` of the step's tokens is published first. The agent's ledger is checked
        before the request and charged after it, as ``Agent.ask`` does. A program that failed to
        reply gives way to a new one.
        """
        program = await self.program(agent, afresh=activity.info().attempt > 1)
        reply = Message(role=Role.ASSISTANT)
        publish = self.shown(step, given)
        if publish is not None:
            window = agent.provider.context_window
            await publish(ContextRead(None, step.context_tokens, window))
        try:
            async for chunk in agent.ask(prompt, program.stream if program else None):
                reply.absorb(chunk)
                if publish is not None:
                    await publish(chunk)
        except asyncio.CancelledError:
            why = activity.cancellation_details()
            if why is None or not why.cancel_requested or not reply.text:
                raise
            reply.cut_short()
        reply.usage = agent.provider.charge(reply.usage)
        return reply

    @activity.defn(name="ostro.reply")
    async def reply(self, step: ReplyStep) -> Message:
        """Return the model's reply, having kept the session up to it, the reply included.

        A step tried again finds what it kept before. A reply it had kept is returned rather
        than asked for twice.
        """
        agent, given = await self.found(step)
        async with OstroPlugin.working():
            if step.session is None:
                return await self.ask(agent, step.whole([], {}), step, given)
            store = OstroPlugin.store(agent)
            held, tools = await asyncio.gather(
                store.load(step.session), Offer.read_tools(store, step.tools_handle),
            )
            place = step.at + len(step.unkept)
            if step.joins and activity.info().attempt > 1 and len(held) > place:
                return held[place]
            await store.append(step.session, step.unkept, step.at)
            prompt = step.whole([*held[: step.at], *step.unkept], tools)
            reply = await self.ask(agent, prompt, step, given)
            if step.joins:
                await store.append(step.session, [reply], place)
            return reply

    @asynccontextmanager
    async def scope(self, name: str, given: Any) -> AsyncGenerator[Context]:
        """Open a kernel with the plugins a step of the agent ``name`` loads, and yield a scope."""
        async with Kernel() as kernel:
            if self._plugins is not None:
                plugins = self._plugins(name, given)
                for plugin in await plugins if inspect.isawaitable(plugins) else plugins:
                    await kernel.load(plugin)
            async with kernel.root.scope() as ctx:
                yield ctx

    @staticmethod
    async def tools(ctx: Context, agent: Agent[Any], servers: AsyncExitStack) -> list[Tool]:
        """List the tools a step offers in ``ctx``: the plugins', then the agent's own.

        The skill reader reads the plugins' skills and the agent's own.
        """
        skills = await ListSkills.listed(ctx, *agent.skills)
        return await ListTools.listed(ctx, *await agent.toolbox(servers, skills))

    @activity.defn(name="ostro.offer")
    async def offer(self, step: OfferStep) -> Offer:
        """List what the step's plugins and the agent's tools offer, and load the session."""
        agent, given = await self.found(step)
        async with self.scope(agent.name, given) as ctx, AsyncExitStack() as servers:
            instructions = await ListInstructions.listed(ctx)
            skills = await ListSkills.listed(ctx)
            tools = [tool.spec for tool in await OstroPlugin.tools(ctx, agent, servers)]
        offered = Offer(instructions=instructions, skills=skills, tools=tools)
        if step.session is not None:
            store = OstroPlugin.store(agent)
            offered.goes_on(await store.load(step.session))
            await offered.keep_tools(store)
        return offered

    @activity.defn(name="ostro.append")
    async def append(self, step: KeepStep) -> None:
        """Keep the messages in the agent's store for the session."""
        agent, _ = await self.found(step)
        async with OstroPlugin.working():
            await OstroPlugin.store(agent).append(step.session, step.messages, step.at)

    @activity.defn(name="ostro.tool")
    async def tool(self, step: ToolStep) -> ToolResult:
        """Run the call with the agent's own tool of that name, publishing the call and result.

        A result too long for the model is cut here, as ``Agent.use`` does, so it never enters
        the workflow's history whole.

        Raises:
            ApplicationError: The agent on the worker has no such tool. It is not tried again.
        """
        agent, given = await self.found(step)
        async with (
            OstroPlugin.working(),
            self.scope(agent.name, given) as ctx,
            AsyncExitStack() as servers,
        ):
            tools = {tool.name: tool for tool in await OstroPlugin.tools(ctx, agent, servers)}
            if step.call.name not in tools:
                raise ApplicationError(
                    f"{agent.name} has no tool named {step.call.name} on this worker",
                    non_retryable=True,
                )
            tool = tools[step.call.name]
            async with self.keeping(tool, again=True):
                return await self.published(agent, tool, step, given)

    async def published(
        self, agent: Agent[Any], tool: Tool, step: ToolStep, given: Any,
    ) -> ToolResult:
        """Return what ``agent`` gets from ``tool`` for the call, publishing it and the result."""
        publish = self.shown(step, given)
        if publish is not None:
            await publish(step.call)
        result = await agent.use(tool, step.call)
        if publish is not None:
            await publish(result)
        return result

    @activity.defn(name="ostro.host")
    async def host(self, step: HostStep) -> None:
        """Take the steps on the queue until the run ends, and hold what they are for.

        That is a program, or the run's project, first set up as it was last kept, and kept once
        more when the run ends.

        Raises:
            ApplicationError: The project could not be set up. It is not tried again.
        """
        queue = step.queue
        async with OstroPlugin.working():
            project = self._projects.get(activity.info().task_queue)
            if step.project is not None:
                if self._project is None:
                    raise ApplicationError(
                        "The OstroPlugin on this worker has no project", non_retryable=True,
                    )
                project = self._project(self.typed(step.given))
                await project.open(step.project)
            if project is not None:
                self._projects[queue] = project
            try:
                async with Worker(activity.client(), task_queue=queue):
                    await asyncio.Event().wait()
            finally:
                self._projects.pop(queue, None)
                if (program := self._programs.pop(queue, None)) is not None:
                    await program.close()
                why = activity.cancellation_details()
                if step.project is not None and why is not None and why.cancel_requested:
                    await self.keep(project, "")

    async def keep(self, project: GitProject, step: str) -> None:
        """Keep the project as ``step`` left it.

        A checkpoint that cannot be pushed is logged, and the next one holds its changes too.
        """
        try:
            await project.save(step)
        except GitError as error:
            activity.logger.warning("A run's project was not kept: %s", error)

    @asynccontextmanager
    async def keeping(self, tool: Tool, *, again: bool) -> AsyncGenerator[None]:
        """Keep the run's project once a call to ``tool`` is done, unless it only reads.

        Args:
            tool: The tool.
            again: Whether a call that is tried again is run again, so what it changed the first
                time is taken back.
        """
        info = activity.info()
        project = self._projects.get(info.task_queue)
        if project is None or tool.reads_only:
            yield
            return
        step = f"{info.workflow_run_id}/{info.activity_id}"
        if again and info.attempt > 1:
            await project.undo(step)
        yield
        await self.keep(project, step)

    async def program(self, agent: Agent[Any], *, afresh: bool = False) -> BaseProgram | None:
        """Return the program the step's queue is for, or None when an API answers ``agent``.

        Args:
            agent: The agent whose provider makes it, when there is none.
            afresh: Whether a new one takes its place.
        """
        info = activity.info()
        held = self._programs.get(info.task_queue)
        if held is not None and not afresh:
            return held
        if held is not None:
            await held.close()
        flow = activity.client().get_workflow_handle(
            info.workflow_id or "", run_id=info.workflow_run_id,
        )
        program = agent.provider.program(lambda call: flow.signal(info.task_queue, call))
        if program is not None:
            self._programs[info.task_queue] = program
        return program

    @activity.defn(name="ostro.use")
    async def use(self, step: ToolStep) -> ToolResult:
        """Run the call with the program's own tool of that name, as ``tool`` does the agent's."""
        agent, given = await self.found(step)
        async with OstroPlugin.working():
            program = await self.program(agent)
            assert program is not None and (tool := program.tool(step.call.name)) is not None
            async with self.keeping(tool, again=False):
                return await self.published(agent, tool, step, given)

    @activity.defn(name="ostro.settle")
    async def settle(self, result: ToolResult) -> None:
        """Give the program the final result of a call. A new one reads it in its first prompt."""
        if (program := self._programs.get(activity.info().task_queue)) is not None:
            await program.settle(result)
