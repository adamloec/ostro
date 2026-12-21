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
and tells each activity which agent to use:

    plugin = OstroPlugin(agent=lambda name, deps: weather)
    client = await Client.connect("localhost:7233", plugins=[plugin])

Needs the ``ostro[temporal]`` extra.
"""

import inspect
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from datetime import timedelta
from typing import Any, ClassVar

from pydantic import BaseModel, Field, TypeAdapter
from temporalio import activity, workflow
from temporalio.common import RetryPolicy
from temporalio.contrib.pydantic import pydantic_data_converter
from temporalio.exceptions import ApplicationError
from temporalio.plugin import SimplePlugin
from temporalio.worker import WorkflowRunner
from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner, SandboxRestrictions

from ostro.agent import Agent, ContextRead, KeepMessages, Run, StreamReply
from ostro.lib.exceptions import LimitError, ProviderError
from ostro.messages import Chunk, Message, Role, ToolCall, ToolResult
from ostro.plugins.durability.base import BaseDurability
from ostro.providers import Prompt, ToolSpec
from ostro.tools import RunTool


class Step(BaseModel):
    """What every activity is given: the agent to find on the worker, and the run's deps."""

    agent: str = Field(description="The name of the agent the step is for.")
    deps: Any = Field(default=None, description="The run's dependencies.")

    @staticmethod
    def of(run: Run[Any]) -> dict[str, Any]:
        """Return the fields every step of ``run`` shares."""
        return {"agent": run.agent.name, "deps": run.deps}


class ReplyStep(Step):
    """What a reply activity is given: what the agent's model is sent, and how full it is."""

    prompt: Prompt = Field(description="What the model is sent.")
    context_tokens: int = Field(
        default=0, description="About how many tokens the prompt starts from, as the run counts.",
    )


class ToolStep(Step):
    """What a tool activity is given: the call to run with the agent's tool."""

    call: ToolCall = Field(description="The model's call.")


class SessionStep(Step):
    """What a store activity is given: the session, and for keeping, the messages."""

    session: str = Field(description="The run's session.")
    messages: list[Message] = Field(default_factory=list, description="The messages to keep.")


class Temporal(BaseDurability):
    """Runs each step of a run in a Temporal workflow as an activity.

    A reply is an ``ostro.reply`` activity and a tool call an ``ostro.tool`` one; the agent's tool
    list is ``ostro.specs``, and the session's loading and keeping ``ostro.load`` and
    ``ostro.append``. A call to a tool nobody offers needs no activity, and comes back as the
    usual error. A tool that orchestrates runs in the workflow, uncut, where it can start a child
    workflow, such as one that runs another agent.
    """

    provides: ClassVar[tuple[type, ...]] = (BaseDurability,)

    reply_seconds: float = Field(default=600, description="How long one reply may take.")
    tool_seconds: float = Field(default=300, description="How long one tool call may take.")
    heartbeat_seconds: float = Field(
        default=60,
        description="How long a reply may go without a chunk before Temporal counts it as "
        "failed. A reply heartbeats with every chunk, so a stopped run reaches it.",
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

    async def reply(self, event: StreamReply) -> Message:
        """Ask for the reply in an ``ostro.reply`` activity.

        Raises:
            ActivityError: The reply failed. Its cause is an ``ApplicationError`` of type
                ``ProviderError`` when the provider refused it, or ``LimitError`` when the
                agent's ledger did, which is not tried again.
        """
        run = event.run
        step = ReplyStep(prompt=event.prompt, context_tokens=run.context_tokens, **Step.of(run))
        return await workflow.execute_activity_method(
            OstroPlugin.reply,
            step,
            start_to_close_timeout=timedelta(seconds=self.reply_seconds),
            heartbeat_timeout=timedelta(seconds=self.heartbeat_seconds),
            retry_policy=RetryPolicy(maximum_attempts=self.attempts),
        )

    async def execute(self, event: RunTool) -> ToolResult:
        """Run the call in an ``ostro.tool`` activity, or a tool that orchestrates here, uncut."""
        if event.tool is None:
            return await RunTool.execute(event)
        if event.tool.orchestrates:
            return await event.tool.run(event.call, event.run.deps)
        step = ToolStep(call=event.call, **Step.of(event.run))
        return await workflow.execute_activity_method(
            OstroPlugin.tool,
            step,
            start_to_close_timeout=timedelta(seconds=self.tool_seconds),
            retry_policy=RetryPolicy(maximum_attempts=self.attempts),
        )

    async def specs(self, run: Run[Any]) -> list[ToolSpec]:
        """List the agent's tools in an ``ostro.specs`` activity."""
        return await workflow.execute_activity_method(
            OstroPlugin.specs,
            Step(**Step.of(run)),
            start_to_close_timeout=timedelta(seconds=self.tool_seconds),
            retry_policy=RetryPolicy(maximum_attempts=self.attempts),
        )

    async def load(self, run: Run[Any]) -> list[Message]:
        """Load the session in an ``ostro.load`` activity."""
        return await workflow.execute_activity_method(
            OstroPlugin.load,
            SessionStep(session=run.session or "", **Step.of(run)),
            start_to_close_timeout=timedelta(seconds=self.tool_seconds),
            retry_policy=RetryPolicy(maximum_attempts=self.attempts),
        )

    async def append(self, event: KeepMessages) -> None:
        """Keep the messages in an ``ostro.append`` activity."""
        run = event.run
        await workflow.execute_activity_method(
            OstroPlugin.append,
            SessionStep(session=run.session or "", messages=event.messages, **Step.of(run)),
            start_to_close_timeout=timedelta(seconds=self.tool_seconds),
            retry_policy=RetryPolicy(maximum_attempts=self.attempts),
        )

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
    Ostro and its HTTP client through the workflow sandbox. An activity finds the agent again on
    the worker, by its name and the run's dependencies, and uses its provider, its store and its
    own tools, opening its MCP servers for the step: tools a kernel's plugins offer are not on
    the worker. The provider found there holds its API key, which never enters a workflow's
    history, and its ledger and store, which keep their connections out of it too.
    """

    def __init__(
        self,
        *,
        agent: Callable[[str, Any], Agent[Any] | Awaitable[Agent[Any]]],
        deps_type: Any = None,
        publish: Callable[[Chunk | ToolCall | ToolResult | ContextRead, Any], Awaitable[None]]
        | None = None,
    ) -> None:
        """Set up the activities.

        Args:
            agent: Returns the agent a step names, given its name and the run's dependencies,
                such as an agent defined once, or one built for the run with its credentials.
            deps_type: The type the run's dependencies validate as on the worker. None leaves
                them as they arrive, decoded from JSON.
            publish: Called with what a run shows live, and the run's dependencies: a
                ``ContextRead`` before each reply, each chunk of the reply as it streams, and
                each tool call before it runs and its result after. A step Temporal tries again
                publishes again. The run itself gets each part whole.
        """
        self._agent = agent
        self._deps = TypeAdapter(deps_type) if deps_type is not None else None
        self._publish = publish
        super().__init__(
            "ostro",
            data_converter=pydantic_data_converter,
            activities=[self.reply, self.tool, self.specs, self.load, self.append],
            workflow_runner=OstroPlugin.passing,
        )

    @staticmethod
    def passing(runner: WorkflowRunner | None) -> WorkflowRunner:
        """Return the worker's sandboxed runner, passing Ostro and its HTTP client through."""
        if runner is not None and not isinstance(runner, SandboxedWorkflowRunner):
            return runner
        restrictions = runner.restrictions if runner else SandboxRestrictions.default
        return SandboxedWorkflowRunner(
            restrictions=restrictions.with_passthrough_modules("ostro", "httpx2"),
        )

    async def found(self, name: str, deps: Any) -> tuple[Agent[Any], Any]:
        """Return the agent named ``name`` and the run's dependencies, typed."""
        typed = self._deps.validate_python(deps) if self._deps is not None else deps
        agent = self._agent(name, typed)
        return (await agent if inspect.isawaitable(agent) else agent), typed

    @activity.defn(name="ostro.reply")
    async def reply(self, step: ReplyStep) -> Message:
        """Stream a reply from the agent's provider, publishing and heartbeating each chunk.

        The run's ``ContextRead`` is published first. The agent's ledger is checked before the
        request and charged after it, as ``Agent.ask`` does.

        Raises:
            ApplicationError: The provider refused the request as it stands, or the ledger
                refused it. It is not tried again, so the workflow hears of it at once.
        """
        agent, deps = await self.found(step.agent, step.deps)
        message = Message(role=Role.ASSISTANT)
        if self._publish is not None:
            window = agent.provider.context_window
            await self._publish(ContextRead(None, step.context_tokens, window), deps)
        try:
            async for chunk in agent.ask(step.prompt, deps):
                activity.heartbeat()
                message.absorb(chunk)
                if self._publish is not None:
                    await self._publish(chunk, deps)
        except (ProviderError, LimitError) as error:
            if isinstance(error, ProviderError) and error.retryable:
                raise
            raise ApplicationError(
                error.message, error.context, type=type(error).__name__, non_retryable=True,
            ) from error
        return message

    @activity.defn(name="ostro.specs")
    async def specs(self, step: Step) -> list[ToolSpec]:
        """List the agent's own tools, each MCP server's included, as the model sees them."""
        agent, _ = await self.found(step.agent, step.deps)
        async with AsyncExitStack() as servers:
            return [tool.spec for tool in await agent.toolbox(servers, agent.skills)]

    @activity.defn(name="ostro.load")
    async def load(self, step: SessionStep) -> list[Message]:
        """Return what the agent's store holds for the session."""
        agent, _ = await self.found(step.agent, step.deps)
        return await agent.store.load(step.session) if agent.store is not None else []

    @activity.defn(name="ostro.append")
    async def append(self, step: SessionStep) -> None:
        """Keep the messages in the agent's store for the session."""
        agent, _ = await self.found(step.agent, step.deps)
        if agent.store is not None:
            await agent.store.append(step.session, step.messages)

    @activity.defn(name="ostro.tool")
    async def tool(self, step: ToolStep) -> ToolResult:
        """Run the call with the agent's own tool of that name, publishing the call and result.

        A result too long for the model is cut here, as ``Agent.use`` does, so it never enters
        the workflow's history whole.

        Raises:
            ApplicationError: The agent on the worker has no such tool. It is not tried again.
        """
        agent, deps = await self.found(step.agent, step.deps)
        async with AsyncExitStack() as servers:
            tools = {tool.name: tool for tool in await agent.toolbox(servers, agent.skills)}
            if step.call.name not in tools:
                raise ApplicationError(
                    f"{agent.name} has no tool named {step.call.name} on this worker",
                    non_retryable=True,
                )
            if self._publish is not None:
                await self._publish(step.call, deps)
            result = await agent.use(tools[step.call.name], step.call, deps)
            if self._publish is not None:
                await self._publish(result, deps)
            return result
