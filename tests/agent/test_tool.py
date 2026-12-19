from pydantic import BaseModel

from ostro.messages import Text, ToolCall, ToolResult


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
