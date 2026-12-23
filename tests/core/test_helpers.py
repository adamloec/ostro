"""Agents among another agent's tools: who they work for, what they may do, and what they use."""

import asyncio
from collections.abc import AsyncGenerator

import pytest

from ostro import Agent, Chunk, Kernel, RunTool, Text, ToolCall, Usage, tool
from ostro.lib.exceptions import LimitError, ProviderError
from ostro.plugins.tools import Approvals
from ostro.providers import Price, Prompt
from ostro.storage import MemoryLedger
from ostro.testing import Scripted, answering, calling

ten = Usage(input_tokens=9, output_tokens=1)
cheap = Price(input=1, output=1)


@tool
async def note(text: str) -> str:
    """Write a note."""
    return f"Noted {text}."


def asking(*tasks: str, name: str = "scout"):
    """Return a reply of ten tokens that gives the helper each task."""
    calls = [
        ToolCall(id=str(at), name=name, arguments=f'{{"task": "{task}"}}')
        for at, task in enumerate(tasks)
    ]
    return calling(*calls).model_copy(update={"usage": ten})


def helper(*replies, **fields) -> Agent:
    """Return the helper, which answers with ``replies``."""
    provider = Scripted(replies=list(replies), price=cheap)
    return Agent(**{
        "name": "scout", "description": "Looks things up.", "provider": provider, **fields,
    })


def lead(scout: Agent, *replies, **fields) -> Agent:
    """Return an agent with ``scout`` among its tools."""
    provider = Scripted(replies=list(replies), price=cheap)
    return Agent(name="lead", provider=provider, tools=[scout], **fields)


async def test_an_agent_among_the_tools_does_a_task_and_its_answer_is_the_result():
    scout = helper(answering("Paris.", ten))
    agent = lead(scout, asking("Capital of France?"), answering("It is Paris.", ten))

    run = await agent.run("Ask the scout.")

    [spec] = agent.provider.prompts[0].tools
    assert (spec.name, spec.description) == ("scout", "Looks things up.")
    assert list(spec.parameters["properties"]) == ["task"]
    [seen] = scout.provider.prompts[0].messages
    assert seen.text == "Capital of France?"
    assert run.added[2].parts[0].content == [Text(text="Paris.")]
    assert run.added[2].beside.total == 10
    assert run.usage.total == 30
    assert run.usage.cost_usd == pytest.approx(30 / 1_000_000)


async def test_the_callers_approvals_decide_on_each_call_its_helper_makes():
    writing = calling(ToolCall(id="w", name="note", arguments='{"text": "x"}'))
    scout = helper(writing, answering("Could not."), tools=[note])
    asked: list[tuple[str, str]] = []

    async def review(event: RunTool) -> str | None:
        asked.append((event.run.agent.name, event.call.name))
        return "No notes."

    async with Kernel() as kernel:
        await kernel.load(Approvals(review=review))
        await lead(scout, asking("Note x."), answering("Done.")).run("Go", kernel=kernel)

    assert asked == [("scout", "note")]
    assert scout.provider.prompts[1].messages[-1].parts[0].content == [Text(text="No notes.")]


async def test_what_helpers_use_together_ends_the_run_at_its_callers_budget():
    looking = calling(ToolCall(id="w", name="note", arguments='{"text": "x"}'))
    looking = looking.model_copy(update={"usage": ten})
    scout = helper(*[looking] * 20, tools=[note])
    run = lead(scout, asking("a", "b"), token_budget=45).stream("Go")

    with pytest.raises(LimitError, match="budget of 45"):
        async for _ in run:
            pass

    assert run.usage.total <= 60
    assert len(run.agent.provider.prompts) == 1


async def test_a_helper_past_its_own_budget_ends_alone_and_its_use_counts():
    scout = helper(answering("Long.", ten), token_budget=5)

    run = await lead(scout, asking("a"), answering("Sorry.", ten)).run("Go")

    [result] = run.added[2].parts
    assert result.is_error and "budget of 5" in result.content[0].text
    assert run.usage.total == 30


async def test_a_helper_is_charged_to_its_callers_ledger_or_its_own():
    shared, own = MemoryLedger(), MemoryLedger()
    replies = asking("a"), answering("Done.", ten)

    await lead(helper(answering("x", ten)), *replies, ledger=shared, scopes=["ada"]).run("Go")
    paid = helper(answering("x", ten), ledger=own, scopes=["scout"])
    await lead(paid, *replies, ledger=shared, scopes=["bob"]).run("Go")

    millionth = 1 / 1_000_000
    assert shared.spent_usd["ada"] == pytest.approx(30 * millionth)
    assert shared.spent_usd["bob"] == pytest.approx(20 * millionth)
    assert own.spent_usd["scout"] == pytest.approx(10 * millionth)


async def test_a_budget_in_dollars_needs_a_price_for_the_helper_too():
    scout = helper(provider=Scripted())

    run = await lead(scout, asking("a"), answering("No."), cost_budget_usd=1).run("Go")

    assert "needs a price" in run.added[2].parts[0].content[0].text


async def test_a_helper_whose_provider_fails_says_so_and_the_run_goes_on():
    class Down(Scripted):
        """Refuses every request."""

        async def stream(self, prompt: Prompt) -> AsyncGenerator[Chunk]:
            raise ProviderError("It is down", retryable=False)
            yield Chunk()

    scout = helper(provider=Down())

    run = await lead(scout, asking("a"), answering("It is down.")).run("Go")

    assert run.added[2].parts[0].is_error
    assert "It is down" in run.added[2].parts[0].content[0].text
    assert run.output == "It is down."


async def test_stopping_the_run_stops_its_helper_and_keeps_what_it_used():
    waiting = asyncio.Event()

    @tool
    async def wait() -> str:
        """Wait."""
        waiting.set()
        await asyncio.Event().wait()
        return ""

    working = calling(ToolCall(id="w", name="wait")).model_copy(update={"usage": ten})
    scout = helper(working, tools=[wait])
    run = lead(scout, asking("a")).stream("Go")

    async def go() -> None:
        async for _ in run:
            pass

    async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
        tasks.create_task(go())
        await waiting.wait()
        run.stop()

    assert run.usage.total == 20
    assert run.added[2].parts[0].is_error
    assert not run.helpers


@pytest.mark.parametrize("fields", [{"description": ""}, {"name": "The scout"}])
def test_an_agent_a_model_could_not_call_is_refused_as_a_tool(fields):
    with pytest.raises(ValueError, match="needs a description"):
        lead(helper(**fields))
