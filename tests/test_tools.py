import pytest
from pydantic import BaseModel, Field

from ostro.messages import Text, ToolCall, ToolResult
from ostro.tools import ListTools, RunTool, Tool


class EchoArgs(BaseModel):
    words: str = Field(description="What to say back.")


async def echo(arguments: EchoArgs) -> str:
    return arguments.words


@pytest.fixture
def make_tool():
    """Return a function making a tool named ``name`` around ``function``."""

    def make(name: str = "echo", function=echo) -> Tool:
        return Tool(name, "Say the words back.", EchoArgs, function)

    return make


async def explode(arguments: BaseModel) -> str:
    raise ValueError("the echo broke")


async def test_a_tool_runs_with_its_validated_arguments(make_tool):
    echoer = make_tool()

    result = await echoer.run(ToolCall(id="1", name="echo", arguments='{"words": "hi"}'))

    assert result == ToolResult(call_id="1", content=[Text(text="hi")])


async def test_invalid_arguments_come_back_as_an_error_the_model_can_read(make_tool):
    echoer = make_tool()

    result = await echoer.run(ToolCall(id="1", name="echo", arguments='{"wor'))

    assert result.is_error
    assert "The arguments are invalid" in result.content[0].text


async def test_a_failing_function_comes_back_as_an_error_the_model_can_read(make_tool):
    exploder = make_tool(function=explode)

    result = await exploder.run(ToolCall(id="1", name="echo", arguments='{"words": "hi"}'))

    assert result == ToolResult(
        call_id="1", content=[Text(text="ValueError: the echo broke")], is_error=True,
    )


async def test_a_tool_describes_its_parameters_as_json_schema(make_tool):
    echoer = make_tool()

    spec = echoer.spec()

    assert spec.parameters["properties"]["words"]["description"] == "What to say back."
    assert spec.parameters["required"] == ["words"]


async def test_tools_offered_in_a_scope_are_listed_for_that_run_alone(kernel, make_tool):
    kernel.root.on(ListTools, ListTools.offering(make_tool("everywhere")))

    async with kernel.root.scope() as run:
        run.on(ListTools, ListTools.offering(make_tool("only_here")))
        in_run = await run.call(ListTools(), ListTools.nothing)
    elsewhere = await kernel.root.call(ListTools(), ListTools.nothing)

    assert [tool.name for tool in in_run] == ["everywhere", "only_here"]
    assert [tool.name for tool in elsewhere] == ["everywhere"]


async def test_a_call_to_an_unknown_tool_comes_back_as_an_error():
    result = await RunTool.execute(RunTool(call=ToolCall(id="1", name="radar"), tool=None))

    missing = Text(text="No tool is named radar")
    assert result == ToolResult(call_id="1", content=[missing], is_error=True)
