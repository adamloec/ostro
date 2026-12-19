"""Approvals: a tool call runs only once its review lets it."""

from ostro import Agent, tool
from ostro.messages import Text, ToolCall, ToolResult
from ostro.plugins.tools import Approvals, ApprovalsConfig
from ostro.tools import RunTool
from tests.scripted import Scripted, answering, calling


@tool
async def delete(path: str) -> str:
    """Delete a file."""
    return f"Deleted {path}."


async def admins_may_delete(event: RunTool) -> str | None:
    if event.call.name != "delete" or event.run.deps == "admin":
        return None
    return "Only an admin may delete files, and this user is not one."


async def test_a_call_runs_only_when_its_review_lets_it(kernel):
    await kernel.load(Approvals, ApprovalsConfig(review=admins_may_delete))
    deleting = ToolCall(id="1", name="delete", arguments='{"path": "a.txt"}')
    replies = [calling(deleting), answering("Done."), calling(deleting), answering("I can't.")]
    agent = Agent(provider=Scripted(replies=replies), tools=[delete])

    allowed = await agent.run("Delete a.txt.", deps="admin", kernel=kernel)
    refused = await agent.run("Delete a.txt.", deps="viewer", kernel=kernel)

    deleted = Text(text="Deleted a.txt.")
    refusal = Text(text="Only an admin may delete files, and this user is not one.")
    assert allowed.added[2].parts == [ToolResult(call_id="1", content=[deleted])]
    assert refused.added[2].parts == [ToolResult(call_id="1", content=[refusal], is_error=True)]
