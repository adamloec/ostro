"""Result limits: a tool result too long for the model is cut down to its start."""

from ostro import Agent, Run, tool
from ostro.messages import File, Text, ToolCall, ToolResult
from ostro.plugins.tools import ResultLimits, ResultLimitsConfig
from ostro.tools import RunTool
from tests.scripted import Scripted


@tool
async def dump(size: int) -> list[Text | File]:
    """Return a long text and a picture."""
    return [Text(text="x" * size), File(media_type="image/png", data=b"png")]


def dumping(size: int) -> RunTool:
    call = ToolCall(id="1", name="dump", arguments=f'{{"size": {size}}}')
    return RunTool(call, dump, Run(Agent(provider=Scripted()), "Dump it."))


async def test_a_result_past_the_limit_keeps_its_start_and_its_files(kernel):
    await kernel.load(ResultLimits, ResultLimitsConfig(max_chars=10))

    short = await kernel.root.call(dumping(10), RunTool.execute)
    long = await kernel.root.call(dumping(25), RunTool.execute)

    assert short.content[0] == Text(text="x" * 10)
    assert long == ToolResult(
        call_id="1",
        content=[
            Text(text="xxxxxxxxxx\n\n[Cut to the first 10 of 25 characters.]"),
            File(media_type="image/png", data=b"png"),
        ],
    )


async def test_a_cut_result_can_be_kept_whole_for_the_model_to_read_later(kernel):
    kept: dict[str, str] = {}

    async def keep(call: ToolCall, text: str) -> str:
        kept[call.id] = text
        return f"The rest is in result {call.id}."

    await kernel.load(ResultLimits, ResultLimitsConfig(max_chars=10, keep=keep))

    result = await kernel.root.call(dumping(25), RunTool.execute)

    assert result.content[0] == Text(text="xxxxxxxxxx\n\nThe rest is in result 1.")
    assert kept == {"1": "x" * 25}
