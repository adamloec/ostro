"""Loop guard: a call a run keeps repeating is refused."""

from ostro import Agent, tool
from ostro.messages import Text, ToolCall, ToolResult
from ostro.plugins.guards import LoopGuard, LoopGuardConfig
from tests.scripted import Scripted, answering, calling


@tool
async def status() -> str:
    """Check whether the job is done."""
    return "Still running."


async def test_a_call_repeated_past_the_limit_is_refused_and_others_still_run(kernel):
    await kernel.load(LoopGuard, LoopGuardConfig(max_repeats=2))
    checking = ToolCall(id="1", name="status", arguments="{}")
    replies = [calling(checking), calling(checking), calling(checking), answering("Not yet.")]
    agent = Agent(provider=Scripted(replies=replies), tools=[status])

    run = await agent.run("Is the job done?", kernel=kernel)

    results = [message.parts[0] for message in run.added[2:7:2]]
    ran = ToolResult(call_id="1", content=[Text(text="Still running.")])
    assert results[:2] == [ran, ran]
    assert isinstance(results[2], ToolResult) and results[2].is_error
    assert "made this call 3 times" in str(results[2].content)
    assert run.text == "Not yet."
