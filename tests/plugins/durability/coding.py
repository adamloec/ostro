"""A coding run in a workflow, and the worker that holds it, a process a test can kill."""

import asyncio
import os
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from temporalio import workflow
from temporalio.client import Client
from temporalio.exceptions import ApplicationError
from temporalio.worker import Worker

with workflow.unsafe.imports_passed_through():
    from ostro import Agent, BasePlugin, Kernel, Run, RunTool, Text, ToolResult, tool
    from ostro.plugins.durability import GitProject
    from ostro.plugins.durability.temporal import OstroPlugin, Temporal
    from ostro.plugins.tools import ApprovalMode, Approvals
    from ostro.plugins.workspaces import LocalWorkspace
    from ostro.providers import Anthropic, ClaudeCode, ClaudeCodeAccount
    from ostro.storage import FileStore, MemoryStore
    from ostro_coding import Coding


@tool
async def look_up(order: str) -> str:
    """Look up an order."""
    return f"{order} shipped"


@dataclass
class Task:
    """What a workflow is asked to do.

    Attributes:
        prompt: What the agent is asked, or None to go on from the session.
        session: The run's session.
        review: Whether a person decides on each call.
        withhold: Text to keep from the model wherever a result holds it.
        breaks_on: A command whose call breaks a plugin.
        token_budget: The agent's.
        hand_off: Whether to continue as new after the first reply.
        project: The name the project's files are kept under, if they are.
        api: Whether the agent asks the API itself, with the coding harness, and not Claude Code.
    """

    prompt: str | None
    session: str | None = "s"
    review: bool = False
    withhold: str | None = None
    breaks_on: str | None = None
    token_budget: int | None = None
    hand_off: bool = False
    project: str | None = None
    api: bool = False


class Watching(BasePlugin):
    """Does to the calls what the task says, in the workflow."""

    task: Task

    async def apply(self, ctx):
        ctx.on(RunTool, self.watch)

    async def watch(self, event, proceed):
        if self.task.breaks_on and self.task.breaks_on in event.call.arguments:
            raise ApplicationError("the plugin broke", non_retryable=True)
        result = await proceed(event)
        if self.task.withhold and self.task.withhold in str(result.content):
            return result.model_copy(update={"content": [Text(text="Withheld.")]})
        return result


@workflow.defn
class CodingFlow:
    """Runs a coding agent, durably."""

    def __init__(self) -> None:
        self.asked: list[str] = []
        self.decisions: dict[str, str | None] = {}
        self.going: Run[str] | None = None

    @workflow.signal
    def decide(self, call_id: str, refusal: str | None) -> None:
        self.decisions[call_id] = refusal

    @workflow.signal
    def stop(self) -> None:
        self.going.stop()

    @workflow.query
    def reviewing(self) -> list[str]:
        return self.asked

    async def review(self, event: RunTool) -> str | None:
        self.asked.append(event.call.id)
        await workflow.wait_condition(lambda: event.call.id in self.decisions)
        return self.decisions[event.call.id]

    @workflow.run
    async def run(self, task: Task) -> dict[str, Any]:
        """Return what the run came to."""

        async def onward(run: Run[Any]) -> None:
            if run.turns:
                workflow.continue_as_new(replace(task, prompt=None, hand_off=False))

        agent = Agent(
            name="api" if task.api else "coder",
            provider=(Anthropic if task.api else ClaudeCode)(model="claude-opus-5-5", api_key=""),
            tools=[look_up],
            store=MemoryStore(), token_budget=task.token_budget,
        )
        async with Kernel() as kernel:
            handing_off = onward if task.hand_off else None
            await kernel.load(Temporal(
                heartbeat_seconds=3, continue_as_new=handing_off, project=task.project,
            ))
            await kernel.load(Watching(task=task))
            if task.review:
                await kernel.load(Approvals(mode=ApprovalMode.ASK, review=self.review))
            self.going = run = agent.stream(task.prompt, session=task.session, kernel=kernel)
            async for _ in run:
                pass
        parts = [part for message in run.added for part in message.parts]
        return {
            "output": run.text,
            "stopped": run.stopped,
            "tokens": run.usage.total,
            "results": {
                part.call_id: [part.is_error, "".join(content.text for content in part.content)]
                for part in parts if isinstance(part, ToolResult)
            },
        }


def on_worker(name: str, given: Any) -> Agent:
    """Return the agent as a worker has it, from what the test set for its process."""
    store = FileStore(directory=Path(os.environ["SESSIONS"]))
    if name == "api":
        asking = Anthropic(
            model="claude-opus-5-5", api_key="sk-mine", base_url=os.environ["ANTHROPIC_BASE_URL"],
        )
        return Agent(name=name, provider=asking, tools=[look_up], store=store)
    account = ClaudeCodeAccount(command=os.environ["PROGRAM"], api_key="sk-mine")
    provider = ClaudeCode(
        model="claude-opus-5-5", root=Path(os.environ["ROOT"]), account=account,
        adapter=os.environ["ADAPTER"],
    )
    return Agent(name=name, provider=provider, tools=[look_up], store=store)


def harness(name: str, given: Any) -> list[BasePlugin]:
    """Return what an agent that asks the API itself works with."""
    root = Path(os.environ["ROOT"])
    return [LocalWorkspace(root=root), Coding()] if name == "api" else []


def project(given: Any) -> GitProject:
    """Return the project, where this process's worker has it."""
    return GitProject(root=Path(os.environ["ROOT"]), url=os.environ.get("REMOTE"))


async def work(address: str, queue: str) -> None:
    """Work on ``queue`` until killed.

    It caches no workflow: Temporal's test server never takes one back from a worker that died.
    Each step of the workflow therefore replays all before it.
    """
    plugin = OstroPlugin(agent=on_worker, plugins=harness, project=project)
    client = await Client.connect(address, plugins=[plugin])
    async with Worker(
        client, task_queue=queue, workflows=[CodingFlow], max_cached_workflows=0,
    ):
        print("ready", flush=True)
        await asyncio.Event().wait()


if __name__ == "__main__":
    asyncio.run(work(*sys.argv[1:]))
