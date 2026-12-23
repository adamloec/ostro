"""The durability base: a durable run does all its I/O through the kernel's durability."""

import sys
import time
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any, ClassVar

import pytest

from ostro import (
    Agent,
    BasePlugin,
    Context,
    KeepMessages,
    ListTools,
    Message,
    Role,
    Run,
    RunTool,
    StreamReply,
    Text,
    ToolCall,
    ToolResult,
    tool,
)
from ostro.plugins.durability import BaseDurability, Offer
from ostro.plugins.guards import InjectionScreen
from ostro.plugins.tools import Approvals
from ostro.protocols.mcp import StdioServer
from ostro.storage import MemoryStore
from ostro.testing import Scripted, answering, calling


class Local(BaseDurability):
    """Does each step here, as a worker would, and notes it: durability without an engine."""

    provides: ClassVar[tuple[type, ...]] = (BaseDurability,)

    steps: list[str] = []

    async def apply(self, ctx: Context) -> None:
        await super().apply(ctx)

    async def reply(self, event: StreamReply) -> Message:
        self.steps.append("reply")
        run, message = event.run, Message(role=Role.ASSISTANT)
        await KeepMessages.append(KeepMessages(run.unkept, run.kept, run))
        async for chunk in await StreamReply.open(event):
            message.absorb(chunk)
        if event.joins:
            await KeepMessages.append(KeepMessages([message], run.start + len(run.messages), run))
        return message

    async def execute(self, event: RunTool) -> ToolResult:
        self.steps.append(event.call.name)
        async with AsyncExitStack() as servers:
            agent = event.run.agent
            tools = {tool.name: tool for tool in await agent.toolbox(servers, agent.skills)}
            return await tools[event.call.name].run(event.call)

    async def offer(self, run: Run[Any]) -> Offer:
        self.steps.append("offer")
        async with AsyncExitStack() as servers:
            tools = await run.agent.toolbox(servers, run.agent.skills)
        offered = Offer(tools=[tool.spec for tool in tools])
        if run.agent.store is not None and run.session is not None:
            offered.goes_on(await run.agent.store.load(run.session))
        return offered

    async def append(self, event: KeepMessages) -> None:
        self.steps.append("append")
        await KeepMessages.append(event)

    @property
    def replaying(self) -> bool:
        return False

    def now(self) -> float:
        return time.monotonic()


@tool
async def city_id(name: str) -> str:
    """Find a city's id."""
    return "city_042"


@tool
async def delete(path: str) -> str:
    """Delete a file."""
    return f"Deleted {path}."


class Deleting(BasePlugin):
    """Offers the delete tool to every run in the kernel."""

    async def apply(self, ctx: Context) -> None:
        ctx.on(ListTools, ListTools.offering(delete))


async def no_deleting(event: RunTool) -> str | None:
    return "Deleting is not allowed." if event.call.name == "delete" else None


async def test_a_durable_run_takes_its_steps_inside_the_wrappers_loaded_before(kernel):
    await kernel.load(Approvals(review=no_deleting))
    local = await kernel.load(Local())
    looking = ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')
    deleting = ToolCall(id="2", name="delete", arguments='{"path": "a.txt"}')
    provider = Scripted(replies=[calling(looking, deleting), answering("Paris is city_042.")])
    agent = Agent(provider=provider, tools=[city_id, delete])

    run = agent.stream("Find Paris.", kernel=kernel)
    pieces = [piece async for piece in run]

    assert local.steps == ["offer", "reply", "city_id", "reply"]
    found, refused = run.added[2].parts
    assert found == ToolResult(call_id="1", content=[Text(text="city_042")])
    assert isinstance(refused, ToolResult) and refused.is_error
    assert pieces[-1] == Text(text="Paris is city_042.")
    assert run.text == "Paris is city_042."


async def test_a_durable_run_opens_no_provider_since_each_reply_is_a_step_of_its_own(kernel):
    class Program(Scripted):
        """A provider that cannot be opened for a run."""

        def opened(self, run: Run[Any]) -> Any:
            raise AssertionError("It was opened for a durable run")

    local = await kernel.load(Local())

    run = await Agent(provider=Program(replies=[answering("Hello.")])).run("Hi.", kernel=kernel)

    assert run.text == "Hello." and local.steps == ["offer", "reply"]


async def test_a_durable_run_lists_mcp_tools_and_keeps_its_session_through_steps(kernel):
    local = await kernel.load(Local())
    script = str(Path(__file__).parents[1] / "protocols" / "mcp" / "mcp_server.py")
    server = StdioServer(command=[sys.executable, script, "--modern"], probe_seconds=2)
    adding = ToolCall(id="1", name="add", arguments='{"a": 2, "b": 3}')
    provider = Scripted(replies=[calling(adding), answering("5.")])
    store = MemoryStore()
    agent = Agent(provider=provider, tools=[server], store=store)

    run = await agent.run("What is 2 + 3?", session="ada", kernel=kernel)

    assert local.steps == ["offer", "reply", "add", "reply"]
    assert [spec.name for spec in provider.prompts[0].tools] == ["add", "fail", "picture"]
    assert run.added[2].parts == [ToolResult(call_id="1", content=[Text(text="5")])]
    assert len(store.sessions["ada"]) == 4


async def test_a_message_sent_as_a_run_is_handed_off_goes_on_under_its_limits(kernel):
    class HandedOff(BaseException):
        """What an engine raises to end the run here."""

    class Handing(Local):
        async def hand_off(self, run: Run[Any]) -> None:
            if run.turns:
                assert run.send("And Oslo.")
                raise HandedOff

        async def append(self, event: KeepMessages) -> None:
            if len(event.messages) > 1:
                assert event.run.send("And Rome.")
            await super().append(event)

    await kernel.load(Handing())
    looking = ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')
    provider, store = Scripted(replies=[calling(looking)]), MemoryStore()
    agent = Agent(provider=provider, tools=[city_id], store=store)

    with pytest.raises(HandedOff):
        await agent.run("Find Paris.", session="ada", kernel=kernel)

    kept = store.sessions["ada"]
    assert [message.text for message in kept[-2:]] == ["And Oslo.", "And Rome."]
    assert [message.starts_run for message in kept] == [True, False, False, False, False]


async def test_an_injection_judge_replies_through_the_durability_and_nothing_else(kernel):
    local = await kernel.load(Local())
    await kernel.load(Deleting())
    judge = Scripted(replies=[answering('{"risk": "high", "reason": "It gives orders."}')])
    await kernel.load(InjectionScreen(judge=judge))
    looking = ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')
    provider = Scripted(replies=[calling(looking), answering("It was withheld.")])
    agent = Agent(provider=provider, tools=[city_id])

    run = await agent.run("Find Paris.", kernel=kernel)

    assert local.steps == ["offer", "reply", "city_id", "offer", "reply", "reply"]
    assert judge.prompts[0].tools == []
    assert [spec.name for spec in provider.prompts[0].tools] == ["delete", "city_id"]
    (withheld,) = run.added[2].parts
    assert isinstance(withheld, ToolResult) and withheld.is_error
