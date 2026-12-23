"""Workflows that run agents durably, for the Temporal plugin's tests."""

import sys
from datetime import timedelta
from pathlib import Path
from typing import Any

from temporalio import workflow

with workflow.unsafe.imports_passed_through():
    from ostro import Agent, Kernel, Run, RunTool, tool
    from ostro.plugins.durability.temporal import Temporal
    from ostro.plugins.guards import InjectionScreen
    from ostro.plugins.observability import Tracing
    from ostro.plugins.tools import Approvals
    from ostro.protocols.mcp import StdioServer
    from ostro.storage import MemoryStore
    from ostro.testing import Scripted
    from tests.core.test_program import Hosting


@tool
async def city_id(name: str) -> str:
    """Find a city's id."""
    return f"{name.lower()}_042"


weather = Agent(
    name="weather",
    provider=Scripted(),
    tools=[
        city_id,
        StdioServer(
            command=[
                sys.executable,
                str(Path(__file__).parents[2] / "protocols" / "mcp" / "mcp_server.py"),
                "--modern",
            ],
        ),
    ],
    store=MemoryStore(),
)
"""The workflow's agent. Its provider, MCP server and store are never used in the workflow: the
activities use the worker's."""

caller = {"user": "ada"}
"""Who the weather workflows run for, which they give their workers."""


@workflow.defn
class Forecast:
    """Runs the weather agent on a prompt, durably."""

    @workflow.run
    async def run(self, prompt: str) -> str:
        """Return the agent's answer."""
        async with Kernel() as kernel:
            await kernel.load(Temporal(given=caller))
            run = await weather.run(prompt, session="ada", kernel=kernel)
        return run.text


@workflow.defn
class SummedForecast:
    """Runs the weather agent on a prompt, durably, summing the conversation up at 100 tokens."""

    @workflow.run
    async def run(self, prompt: str) -> str:
        """Return the agent's answer."""
        summing = weather.model_copy(update={"compact_at_tokens": 100})
        async with Kernel() as kernel:
            await kernel.load(Temporal(given=caller))
            run = await summing.run(prompt, session="ada", kernel=kernel)
        return run.text


@workflow.defn
class MovedForecast:
    """Runs the weather agent as SummedForecast does, continuing as new before its first reply."""

    @workflow.run
    async def run(self, prompt: str | None) -> str:
        """Return the agent's answer, from the workflow run that finishes the agent's run."""
        summing = weather.model_copy(update={"compact_at_tokens": 100})
        async with Kernel() as kernel:
            await kernel.load(Temporal(given=caller, continue_as_new=MovedForecast.hand_off))
            run = await summing.run(prompt, session="ada", kernel=kernel)
        return run.text

    @staticmethod
    async def hand_off(run: Run[Any]) -> None:
        """Continue as new once: in the run given the prompt."""
        if run.prompt is not None:
            workflow.continue_as_new(None)


@workflow.defn
class ShapedForecast:
    """Runs the weather agent on a prompt, durably, for an answer that fits a JSON schema."""

    @workflow.run
    async def run(self, prompt: str) -> dict[str, Any]:
        """Return the agent's answer."""
        schema = {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}
        shaped = Agent[Any](name=weather.name, provider=weather.provider, output=schema)
        async with Kernel() as kernel:
            await kernel.load(Temporal())
            return (await shaped.run(prompt, kernel=kernel)).output


@workflow.defn
class StoppableForecast:
    """Runs the weather agent on a prompt, durably, until it answers or is told to stop."""

    going: Run[str] | None = None

    @workflow.signal
    def stop(self) -> None:
        """Stop the run."""
        if self.going is not None:
            self.going.stop()

    @workflow.signal
    def send(self, text: str) -> None:
        """Send the run a message."""
        if self.going is not None:
            self.going.send(text)

    @workflow.run
    async def run(self, prompt: str) -> list[str]:
        """Return the text of each message the run added."""
        async with Kernel() as kernel:
            await kernel.load(Temporal(given=caller))
            self.going = weather.stream(prompt, session="ada", kernel=kernel)
            async for _ in self.going:
                pass
        return [message.text for message in self.going.added]


@workflow.defn
class TracedForecast:
    """Runs the weather agent on a prompt, durably, traced through the global tracer provider."""

    @workflow.run
    async def run(self, prompt: str) -> str:
        """Return the agent's answer."""
        async with Kernel() as kernel:
            await kernel.load(Temporal(given=caller))
            await kernel.load(Tracing())
            run = await weather.run(prompt, session="ada", kernel=kernel)
        return run.text


@workflow.defn
class ScreenedForecast:
    """Runs the weather agent on a prompt, durably, with a judge screening its tool results."""

    @workflow.run
    async def run(self, prompt: str) -> str:
        """Return the agent's answer."""
        async with Kernel() as kernel:
            await kernel.load(Temporal(given=caller))
            await kernel.load(InjectionScreen(judge=Scripted()))
            run = await weather.run(prompt, session="ada", kernel=kernel)
        return run.text


@workflow.defn
class ApprovedForecast:
    """Runs the weather agent on a prompt, durably, each call waiting on a person's decision."""

    def __init__(self) -> None:
        """Start with no decisions."""
        self.decisions: dict[str, str | None] = {}

    @workflow.signal
    def decide(self, call_id: str, refusal: str | None) -> None:
        """Take a person's decision on a call: None lets it run, else why it may not."""
        self.decisions[call_id] = refusal

    async def review(self, event: RunTool) -> str | None:
        """Wait for the decision on the call, and refuse it when none comes within a day."""
        try:
            await workflow.wait_condition(
                lambda: event.call.id in self.decisions, timeout=timedelta(days=1),
            )
        except TimeoutError:
            return "No one decided in time."
        return self.decisions.pop(event.call.id)

    @workflow.run
    async def run(self, prompt: str) -> str:
        """Return the agent's answer."""
        async with Kernel() as kernel:
            await kernel.load(Temporal(given=caller))
            await kernel.load(Approvals(review=self.review))
            run = await weather.run(prompt, session="ada", kernel=kernel)
        return run.text


@workflow.defn
class HandedOffForecast:
    """Runs the weather agent on a prompt, durably, continuing as new before its second reply."""

    @workflow.run
    async def run(self, prompt: str | None) -> str:
        """Return the agent's answer, from the workflow run that finishes the agent's run."""
        async with Kernel() as kernel:
            await kernel.load(Temporal(given=caller, continue_as_new=HandedOffForecast.hand_off))
            run = await weather.run(prompt, session="ada", kernel=kernel)
        return run.text

    @staticmethod
    async def hand_off(run: Run[Any]) -> None:
        """Continue as new once: in the run given the prompt, after its first reply."""
        if run.prompt is not None and run.turns:
            workflow.continue_as_new(None)


@workflow.defn
class Research:
    """Runs the researcher agent on a question, durably, as a workflow of its own."""

    @workflow.run
    async def run(self, question: str) -> str:
        """Return the researcher's answer."""
        async with Kernel() as kernel:
            await kernel.load(Temporal())
            run = await researcher.run(question, kernel=kernel)
        return run.text


@tool(orchestrates=True)
async def research(question: str) -> str:
    """Ask the researcher, who works in a workflow of its own."""
    return await workflow.execute_child_workflow(Research.run, question)


researcher = Agent(name="researcher", provider=Scripted())
"""The agent the lead's research tool runs, as a child workflow."""

lead = Agent(name="lead", provider=Scripted(), tools=[research])
"""An agent with another agent as a tool."""


@workflow.defn
class Lead:
    """Runs the lead agent on a prompt, durably."""

    @workflow.run
    async def run(self, prompt: str) -> str:
        """Return the lead's answer."""
        async with Kernel() as kernel:
            await kernel.load(Temporal())
            run = await lead.run(prompt, kernel=kernel)
        return run.text


scout = Agent(
    name="scout", description="Looks things up.", provider=Scripted(), tools=[city_id],
)
"""An agent the chief gives tasks to."""

chief = Agent(name="chief", provider=Scripted(), tools=[scout], store=MemoryStore())
"""An agent with another among its tools."""


@workflow.defn
class Delegate:
    """Runs the chief agent on a prompt, durably, turning down what its scout asks when told to."""

    @workflow.run
    async def run(self, prompt: str, refuse: bool) -> tuple[str, int]:
        """Return the chief's answer, and the tokens used in all."""

        async def review(event: RunTool) -> str | None:
            return f"Not for the {event.run.agent.name}." if refuse else None

        async with Kernel() as kernel:
            await kernel.load(Temporal(continue_as_new=Delegate.never))
            await kernel.load(Approvals(review=review))
            run = await chief.run(prompt, session="s", kernel=kernel)
        return run.text, run.usage.total

    @staticmethod
    async def never(run: Run) -> None:
        """Check that only the chief's own run would ever be handed off."""
        assert run.agent.name == "chief"


coder = Agent(name="coder", provider=Scripted(), instructions="Fix what is asked.")
"""An agent whose tools are all its worker's plugins'."""


@workflow.defn
class Repair:
    """Runs the coder agent on a prompt, durably, in the repository its workers are given."""

    @workflow.run
    async def run(self, prompt: str, repo: str) -> str:
        """Return the agent's answer."""
        async with Kernel() as kernel:
            await kernel.load(Temporal(given={"repo": repo}))
            run = await coder.run(prompt, kernel=kernel)
        return run.text


hosted = Agent(name="hosted", provider=Hosting(), tools=[city_id], store=MemoryStore())
"""An agent whose provider runs a program, which only its worker's starts."""


@workflow.defn
class HostedForecast:
    """Runs the hosted agent on a prompt, durably."""

    @workflow.run
    async def run(self, prompt: str) -> str:
        """Return the agent's answer."""
        async with Kernel() as kernel:
            await kernel.load(Temporal(given=caller))
            run = await hosted.run(prompt, session="ada", kernel=kernel)
        return run.text
