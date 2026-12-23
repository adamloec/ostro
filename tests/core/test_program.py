"""A provider's program: an agent with a loop of its own, held to the run's."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Awaitable, Callable
from typing import Any

import pytest

from ostro import Agent, Chunk, RunTool, Text, Tool, ToolCall, ToolResult, tool
from ostro.providers import BaseProgram, Prompt
from ostro.testing import Scripted, answering, calling
from tests.core.test_durability import Local

type Perform = Callable[[ToolCall], Awaitable[ToolResult]]


class Program(BaseProgram):
    """Gives its provider's replies, runs a ``shell`` tool of its own, and notes what happens."""

    def __init__(self, provider: Hosting, perform: Perform) -> None:
        self.provider, self.perform = provider, perform
        self.seen: list[Any] = []
        self.running = self.most = 0

    async def stream(self, prompt: Prompt) -> AsyncGenerator[Chunk]:
        self.seen.append("reply")
        for call in self.provider.aside:
            self.seen.append(await self.perform(call))
        async for chunk in self.provider.stream(prompt):
            yield chunk

    async def shell(self, command: str) -> str:
        """Run a command."""
        self.running += 1
        self.most = max(self.most, self.running)
        await asyncio.sleep(0)
        self.running -= 1
        return f"ran {command}"

    def tool(self, name: str) -> Tool | None:
        return Tool.of(self.shell, None, runs_alone=True) if name == "shell" else None

    async def settle(self, result: ToolResult) -> None:
        self.seen.append(result)

    async def close(self) -> None:
        self.seen.append("closed")


class Hosting(Scripted):
    """A provider whose runs are each answered by a ``Program``."""

    aside: list[ToolCall] = []
    programs: list[Any] = []

    @property
    def compact_at_tokens(self) -> int | None:
        return None

    def program(self, perform: Perform) -> BaseProgram:
        self.programs.append(Program(self, perform))
        return self.programs[-1]


@tool
async def city_id(name: str) -> str:
    """Find a city's id."""
    return f"{name.lower()}_042"


def finding(call_id: str) -> ToolCall:
    return ToolCall(id=call_id, name="city_id", arguments='{"name": "Paris"}')


def running(call_id: str) -> ToolCall:
    return ToolCall(id=call_id, name="shell", arguments='{"command": "ls"}')


def result(call_id: str, text: str, *, is_error: bool = False) -> ToolResult:
    return ToolResult(call_id=call_id, content=[Text(text=text)], is_error=is_error)


async def shout(event: RunTool, proceed) -> ToolResult:
    """Refuse a call whose id says so, and put any other's result in capitals."""
    if event.call.id == "refused":
        return result("refused", "denied", is_error=True)
    done = await proceed(event)
    return done.model_copy(update={"content": [Text(text=done.content[0].text.upper())]})


async def test_a_program_answers_a_run_and_is_given_each_result_as_the_model_reads_it(kernel):
    kernel.root.on(RunTool, shout)
    calls = [
        finding("theirs"), running("own"), running("refused"), ToolCall(id="lost", name="nobody"),
    ]
    provider = Hosting(replies=[calling(*calls), answering("Done.")])

    run = await Agent(provider=provider, tools=[city_id]).run("Go.", kernel=kernel)

    results = run.added[2].parts
    assert run.output == "Done."
    assert results[:3] == [
        result("theirs", "PARIS_042"),
        result("own", "RAN LS"),
        result("refused", "denied", is_error=True),
    ]
    assert results[3].is_error
    [program] = provider.programs
    start, *settled, again, closed = program.seen
    assert (start, again, closed) == ("reply", "reply", "closed")
    assert settled == results


async def test_a_programs_own_tool_runs_alone_when_it_says_so():
    provider = Hosting(replies=[calling(running("1"), running("2")), answering("Done.")])

    await Agent(provider=provider).run("Go.")

    assert provider.programs[0].most == 1


async def test_a_call_a_program_makes_outside_its_reply_goes_through_the_plugins(kernel):
    kernel.root.on(RunTool, shout)
    provider = Hosting(replies=[answering("Done.")], aside=[running("own"), running("refused")])

    run = await Agent(provider=provider).run("Go.", kernel=kernel)

    done, refused = result("own", "RAN LS"), result("refused", "denied", is_error=True)
    assert provider.programs[0].seen == ["reply", done, done, refused, refused, "closed"]
    assert [message.text for message in run.added] == ["Go.", "Done."]


async def test_each_run_has_a_program_of_its_own_closed_however_the_run_ends():
    provider = Hosting(replies=[answering("Done.")])
    agent = Agent(provider=provider)

    await agent.run("Go.")
    with pytest.raises(IndexError):
        await agent.run("Again.")
    await agent.preview("What would you send?")

    assert [program.seen for program in provider.programs] == [
        ["reply", "closed"], ["reply", "closed"], ["closed"],
    ]


async def test_a_run_stopped_in_a_tool_gives_its_program_the_unfinished_result():
    @tool
    async def wait() -> str:
        """Wait to be stopped."""
        run.stop()
        await asyncio.Event().wait()
        return "Never."

    provider = Hosting(replies=[calling(ToolCall(id="1", name="wait"))])
    run = Agent(provider=provider, tools=[wait]).stream("Go.")

    async for _ in run:
        pass

    unfinished = result("1", run.unfinished, is_error=True)
    assert provider.programs[0].seen == ["reply", unfinished, "closed"]


async def test_an_agent_leaves_summing_up_to_a_program_that_does_it_itself():
    assert Agent(provider=Hosting()).compact_at_tokens is None


async def test_a_durability_that_hosts_no_program_refuses_a_run_that_needs_one(kernel):
    local = await kernel.load(Local())

    with pytest.raises(ValueError, match="Local cannot host scripted"):
        await Agent(provider=Hosting(replies=[answering("Hi.")])).run("Hi.", kernel=kernel)

    assert local.steps == []
