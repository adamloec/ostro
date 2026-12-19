"""Temporal — durable runs: each model reply and tool call is an activity of the run's workflow.

In the workflow, load ``Temporal`` into the kernel the run runs in:

    @workflow.defn
    class Forecast:
        @workflow.run
        async def run(self, prompt: str) -> str:
            async with Kernel() as kernel:
                await kernel.load(Temporal)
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

from ostro.agent import Agent, StreamReply
from ostro.messages import Chunk, Message, Role, ToolCall, ToolResult
from ostro.plugins.durability.base import BaseDurability
from ostro.providers import Prompt
from ostro.tools import RunTool


class ReplyStep(BaseModel):
    """What a reply activity is given: whose model to ask, and what."""

    agent: str = Field(description="The name of the agent whose model is asked.")
    prompt: Prompt = Field(description="What the model is sent.")
    deps: Any = Field(default=None, description="The run's dependencies.")


class ToolStep(BaseModel):
    """What a tool activity is given: whose tool to run, and the call."""

    agent: str = Field(description="The name of the agent whose tool runs.")
    call: ToolCall = Field(description="The model's call.")
    deps: Any = Field(default=None, description="The run's dependencies.")


class TemporalConfig(BaseModel):
    """How long each activity may take, and how often Temporal tries it."""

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


class Temporal(BaseDurability[TemporalConfig]):
    """Runs each reply and tool call of a run in a Temporal workflow as an activity.

    A reply is an ``ostro.reply`` activity, and a tool call an ``ostro.tool`` one. A call to a
    tool nobody offers needs no activity, and comes back as the usual error.
    """

    provides: ClassVar[tuple[type, ...]] = (BaseDurability,)

    async def reply(self, event: StreamReply) -> Message:
        """Ask for the reply in an ``ostro.reply`` activity."""
        step = ReplyStep(agent=event.run.agent.name, prompt=event.prompt, deps=event.run.deps)
        return await workflow.execute_activity_method(
            OstroPlugin.reply,
            step,
            start_to_close_timeout=timedelta(seconds=self.config.reply_seconds),
            heartbeat_timeout=timedelta(seconds=self.config.heartbeat_seconds),
            retry_policy=RetryPolicy(maximum_attempts=self.config.attempts),
        )

    async def execute(self, event: RunTool) -> ToolResult:
        """Run the call in an ``ostro.tool`` activity."""
        if event.tool is None:
            return await RunTool.execute(event)
        step = ToolStep(agent=event.run.agent.name, call=event.call, deps=event.run.deps)
        return await workflow.execute_activity_method(
            OstroPlugin.tool,
            step,
            start_to_close_timeout=timedelta(seconds=self.config.tool_seconds),
            retry_policy=RetryPolicy(maximum_attempts=self.config.attempts),
        )


class OstroPlugin(SimplePlugin):
    """The worker's side of durable runs, given to the Temporal client.

    It registers the ``ostro.reply`` and ``ostro.tool`` activities, converts what they take and
    return with pydantic, and passes Ostro and its HTTP client through the workflow sandbox. An
    activity finds the agent again on the worker, by its name and the run's dependencies, and
    uses its provider and its own tools: tools a kernel's plugins offer are not on the worker.
    The provider found there holds its API key, which never enters a workflow's history.
    """

    def __init__(
        self,
        *,
        agent: Callable[[str, Any], Agent[Any] | Awaitable[Agent[Any]]],
        deps_type: Any = None,
        publish: Callable[[Chunk, Any], Awaitable[None]] | None = None,
    ) -> None:
        """Set up the activities.

        Args:
            agent: Returns the agent a step names, given its name and the run's dependencies,
                such as an agent defined once, or one built for the run with its credentials.
            deps_type: The type the run's dependencies validate as on the worker. None leaves
                them as they arrive, decoded from JSON.
            publish: Called with each chunk of a reply as it streams, and the run's
                dependencies, to show the reply live. The run itself gets each part whole.
        """
        self._agent = agent
        self._deps = TypeAdapter(deps_type) if deps_type is not None else None
        self._publish = publish
        super().__init__(
            "ostro",
            data_converter=pydantic_data_converter,
            activities=[self.reply, self.tool],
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
        """Stream a reply from the agent's provider, publishing and heartbeating each chunk."""
        agent, deps = await self.found(step.agent, step.deps)
        message = Message(role=Role.ASSISTANT)
        async for chunk in agent.provider.stream(step.prompt):
            activity.heartbeat()
            message.absorb(chunk)
            if self._publish is not None:
                await self._publish(chunk, deps)
        return message

    @activity.defn(name="ostro.tool")
    async def tool(self, step: ToolStep) -> ToolResult:
        """Run the call with the agent's own tool of that name.

        Raises:
            ApplicationError: The agent on the worker has no such tool. It is not tried again.
        """
        agent, deps = await self.found(step.agent, step.deps)
        async with AsyncExitStack() as servers:
            tools = {tool.name: tool for tool in await agent.toolbox(servers)}
            if step.call.name not in tools:
                raise ApplicationError(
                    f"{agent.name} has no tool named {step.call.name} on this worker",
                    non_retryable=True,
                )
            return await tools[step.call.name].run(step.call, deps)
