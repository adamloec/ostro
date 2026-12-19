from ostro.agent import ListTools, RunTool
from ostro.messages import Text, ToolCall, ToolResult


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
