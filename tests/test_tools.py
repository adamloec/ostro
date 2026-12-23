import asyncio
import gc
import threading
import time
import weakref
from dataclasses import replace
from datetime import date
from typing import Annotated

import pytest
from pydantic import BaseModel, Field

from ostro import Agent, Result, Run, tool
from ostro.messages import Text, ToolCall, ToolResult
from ostro.testing import Scripted, answering, calling
from ostro.tools import ListTools, RunTool


@tool
async def echo(
    words: Annotated[str, Field(description="What to say back.")], times: int = 1,
) -> str:
    """Say the words back."""
    return " ".join([words] * times)


@tool
async def greet(deps: dict[str, str], greeting: str) -> str:
    """Greet the user the run is for."""
    return f"{greeting}, {deps['user']}"


class Invoice(BaseModel):
    number: str
    due: date


@tool
async def overdue() -> Result:
    """List the invoices that are overdue."""
    return Result("1 invoice is overdue.", data=[Invoice(number="INV-7", due=date(2026, 1, 2))])


@tool
def tangled() -> Result:
    """Return data JSON cannot hold."""
    return Result("Done.", data=object())


@tool(timeout_seconds=0.01)
async def stall(words: str) -> str:
    """Take too long."""
    await asyncio.sleep(5)
    return words


@tool
def where(deps: dict[str, str], words: str) -> str:
    """Say where it ran, for the run's user."""
    ran = "the loop" if threading.current_thread() is threading.main_thread() else "a thread"
    return f"{words}, {deps['user']}, from {ran}"


@tool(timeout_seconds=0.01)
def doze(words: str) -> str:
    """Block too long."""
    time.sleep(0.2)
    return words


@tool
async def explode(words: str) -> str:
    """Break."""
    raise ValueError("the echo broke")


async def test_a_tool_runs_with_its_validated_arguments():
    result = await echo.run(ToolCall(id="1", name="echo", arguments='{"words": "hi", "times": 2}'))

    assert result == ToolResult(call_id="1", content=[Text(text="hi hi")])


async def test_a_tool_is_made_from_the_functions_name_docstring_and_parameters():
    spec = echo.spec

    assert spec.name == "echo"
    assert spec.description == "Say the words back."
    assert spec.parameters["properties"]["words"]["description"] == "What to say back."
    assert spec.parameters["properties"]["times"]["default"] == 1
    assert spec.parameters["required"] == ["words"]


async def test_a_tools_schema_is_closed_and_has_no_titles():
    spec = echo.spec
    extra = ToolCall(id="1", name="echo", arguments='{"words": "hi", "loud": true}')

    refused = await echo.run(extra)

    assert spec.parameters["additionalProperties"] is False
    assert "title" not in spec.parameters and "title" not in spec.parameters["properties"]["words"]
    assert refused.is_error


def test_a_function_is_made_into_a_tool_once():
    async def look(city: str) -> str:
        """Look at a city."""
        return city

    assert tool(look) is tool(look)
    assert tool(look) is not tool(look, timeout_seconds=5)


def test_a_tool_that_only_reads_says_so_beside_its_spec():
    async def look(city: str) -> str:
        """Look at a city."""
        return city

    marked = tool(look, reads_only=True)

    assert marked.reads_only and marked.spec.reads_only
    assert not tool(look).reads_only


def test_a_tool_that_runs_alone_says_so_beside_its_spec():
    async def change(city: str) -> str:
        """Change a city."""
        return city

    marked = tool(change, runs_alone=True)

    assert marked.runs_alone and marked.spec.runs_alone
    assert not tool(change).runs_alone


async def test_a_tool_takes_the_runs_deps_which_the_model_never_sees():
    call = ToolCall(id="1", name="greet", arguments='{"greeting": "Hello"}')

    result = await greet.run(call, {"user": "Ada"})

    assert result == ToolResult(call_id="1", content=[Text(text="Hello, Ada")])
    assert list(greet.spec.parameters["properties"]) == ["greeting"]
    assert greet.takes_deps and not echo.takes_deps


class Shop:
    def __init__(self, customer: str) -> None:
        self.customer = customer

    @tool(reads_only=True)
    async def status(self, order: str) -> str:
        """Get an order's status."""
        return f"{self.customer}'s order {order} is on its way"

    @tool
    def refund(self, order: str) -> str:
        """Refund an order."""
        ran = "the loop" if threading.current_thread() is threading.main_thread() else "a thread"
        return f"{self.customer}'s order {order} is refunded from {ran}"


async def test_a_method_is_a_tool_of_each_object_which_the_model_never_sees():
    call = ToolCall(id="1", name="status", arguments='{"order": "42"}')
    ada, bob = Shop("Ada"), Shop("Bob")

    results = await asyncio.gather(ada.status.run(call), bob.status.run(call))

    texts = [result.content[0].text for result in results]
    assert texts == ["Ada's order 42 is on its way", "Bob's order 42 is on its way"]
    assert ada.status.spec.name == "status" and ada.status.spec.reads_only
    assert list(ada.status.spec.parameters["properties"]) == ["order"]
    assert ada.status.parameters is bob.status.parameters


async def test_a_plain_method_runs_in_a_thread():
    call = ToolCall(id="1", name="refund", arguments='{"order": "42"}')

    result = await Shop("Ada").refund.run(call)

    assert result.content == [Text(text="Ada's order 42 is refunded from a thread")]


async def test_an_agent_runs_a_method_on_the_object_it_was_given():
    asked = calling(ToolCall(id="1", name="status", arguments='{"order": "42"}'))
    provider = Scripted(replies=[asked, answering("It is on its way.")])

    await Agent(provider=provider, tools=[Shop("Ada").status]).run("Where is order 42?")

    [result] = provider.prompts[1].messages[-1].parts
    assert result.content == [Text(text="Ada's order 42 is on its way")]


async def test_a_method_without_its_object_is_refused_before_the_model_is_asked():
    provider = Scripted(replies=[answering("Hi.")])

    with pytest.raises(TypeError, match="status is a method"):
        await Agent(provider=provider, tools=[Shop.status]).run("Where is order 42?")

    assert provider.prompts == []


def test_an_object_is_let_go_once_its_tools_are():
    shop = Shop("Ada")
    kept = weakref.ref(shop)
    assert shop.status.spec.name == "status"

    del shop
    gc.collect()

    assert kept() is None


async def test_invalid_arguments_come_back_as_an_error_the_model_can_read():
    result = await echo.run(ToolCall(id="1", name="echo", arguments='{"wor'))

    failure = result.content[0]
    assert result.is_error
    assert isinstance(failure, Text) and "The arguments are invalid" in failure.text


async def test_a_failing_function_comes_back_as_an_error_the_model_can_read():
    result = await explode.run(ToolCall(id="1", name="explode", arguments='{"words": "hi"}'))

    assert result == ToolResult(
        call_id="1", content=[Text(text="ValueError: the echo broke")], is_error=True,
    )


async def test_a_call_past_its_timeout_is_stopped_and_comes_back_as_an_error():
    result = await stall.run(ToolCall(id="1", name="stall", arguments='{"words": "hi"}'))

    stopped = Text(text="The tool ran past 0.01 seconds and was stopped")
    assert result == ToolResult(call_id="1", content=[stopped], is_error=True)
    assert stall.timeout_seconds == 0.01 and echo.timeout_seconds is None


async def test_a_plain_function_runs_in_a_thread_with_the_runs_deps():
    call = ToolCall(id="1", name="where", arguments='{"words": "Hello"}')

    result = await where.run(call, {"user": "Ada"})

    assert result == ToolResult(call_id="1", content=[Text(text="Hello, Ada, from a thread")])
    assert list(where.spec.parameters["properties"]) == ["words"]


async def test_a_plain_function_past_its_timeout_comes_back_as_an_error():
    result = await doze.run(ToolCall(id="1", name="doze", arguments='{"words": "hi"}'))

    stopped = Text(text="The tool ran past 0.01 seconds and was stopped")
    assert result == ToolResult(call_id="1", content=[stopped], is_error=True)


async def test_tools_offered_in_a_scope_are_listed_for_that_run_alone(kernel):
    kernel.root.on(ListTools, ListTools.offering(replace(echo, name="everywhere")))

    async with kernel.root.scope() as run:
        run.on(ListTools, ListTools.offering(replace(echo, name="only_here")))
        in_run = await run.call(ListTools(), ListTools.nothing)
    elsewhere = await kernel.root.call(ListTools(), ListTools.nothing)

    assert [tool.name for tool in in_run] == ["everywhere", "only_here"]
    assert [tool.name for tool in elsewhere] == ["everywhere"]


async def test_a_call_to_an_unknown_tool_comes_back_as_an_error():
    run = Run(Agent(provider=Scripted()), "Radar?")
    event = RunTool(call=ToolCall(id="1", name="radar"), tool=None, run=run)

    result = await RunTool.execute(event)

    missing = Text(text="No tool is named radar")
    assert result == ToolResult(call_id="1", content=[missing], is_error=True)


async def test_a_tool_gives_the_application_data_beside_what_the_model_reads():
    result = await overdue.run(ToolCall(id="1", name="overdue"))

    assert result.content == [Text(text="1 invoice is overdue.")]
    assert result.data == [{"number": "INV-7", "due": "2026-01-02"}]
    assert ToolResult.model_validate_json(result.model_dump_json()) == result


async def test_data_json_cannot_hold_is_an_error_the_model_reads():
    result = await tangled.run(ToolCall(id="1", name="tangled"))

    assert result.is_error and result.data is None
    (said,) = result.content
    assert isinstance(said, Text) and "Unable to serialize" in said.text
