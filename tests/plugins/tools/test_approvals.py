"""Approvals: a tool call runs only as the mode allows, and the mode can change at any time."""

from ostro import Agent, tool
from ostro.messages import Text, ToolCall, ToolResult
from ostro.plugins.tools import ApprovalMode, Approvals
from ostro.testing import Scripted, answering, calling
from ostro.tools import RunTool


@tool
async def delete(path: str) -> str:
    """Delete a file."""
    return f"Deleted {path}."


@tool(reads_only=True)
async def peek(path: str) -> str:
    """Read a file."""
    return f"{path} holds notes."


async def admins_may_delete(event: RunTool) -> str | None:
    if event.call.name != "delete" or "admin" in event.run.agent.scopes:
        return None
    return "Only an admin may delete files, and this user is not one."


async def test_a_call_runs_only_when_its_review_lets_it(kernel):
    await kernel.load(Approvals(review=admins_may_delete))
    deleting = ToolCall(id="1", name="delete", arguments='{"path": "a.txt"}')
    replies = [calling(deleting), answering("Done."), calling(deleting), answering("I can't.")]
    provider = Scripted(replies=replies)
    admins = Agent(provider=provider, tools=[delete], scopes=["admin"])
    viewers = Agent(provider=provider, tools=[delete], scopes=["viewer"])

    allowed = await admins.run("Delete a.txt.", kernel=kernel)
    refused = await viewers.run("Delete a.txt.", kernel=kernel)

    deleted = Text(text="Deleted a.txt.")
    refusal = Text(text="Only an admin may delete files, and this user is not one.")
    assert allowed.added[2].parts == [ToolResult(call_id="1", content=[deleted])]
    assert refused.added[2].parts == [ToolResult(call_id="1", content=[refusal], is_error=True)]


async def test_ask_mode_reviews_only_the_tools_that_change_things(kernel):
    reviewed: list[str] = []

    async def note(event: RunTool) -> str | None:
        reviewed.append(event.call.name)
        return None

    await kernel.load(Approvals(review=note))
    peeking = ToolCall(id="1", name="peek", arguments='{"path": "a.txt"}')
    deleting = ToolCall(id="2", name="delete", arguments='{"path": "a.txt"}')
    replies = [calling(peeking, deleting), answering("Done.")]

    await Agent(provider=Scripted(replies=replies), tools=[peek, delete]).run("Go.", kernel=kernel)

    assert reviewed == ["delete"]


async def test_read_mode_runs_only_tools_that_read_and_tells_the_model_why(kernel):
    await kernel.load(Approvals(mode=ApprovalMode.READ))
    peeking = ToolCall(id="1", name="peek", arguments='{"path": "a.txt"}')
    deleting = ToolCall(id="2", name="delete", arguments='{"path": "a.txt"}')
    replies = [calling(peeking, deleting), answering("I read it, and could not delete it.")]
    agent = Agent(provider=Scripted(replies=replies), tools=[peek, delete])

    run = await agent.run("Read a.txt, then delete it.", kernel=kernel)

    read = ToolResult(call_id="1", content=[Text(text="a.txt holds notes.")])
    refused = ToolResult(call_id="2", content=[Text(text=Approvals.refused)], is_error=True)
    assert run.added[2].parts == [read, refused]


async def test_the_mode_can_change_in_the_middle_of_a_run(kernel):
    approvals = await kernel.load(Approvals(mode=ApprovalMode.AUTO))

    @tool
    async def lock() -> str:
        """Turn changes off."""
        approvals.mode = ApprovalMode.READ
        return "Locked."

    locking = ToolCall(id="1", name="lock", arguments="{}")
    deleting = ToolCall(id="2", name="delete", arguments='{"path": "a.txt"}')
    replies = [calling(locking), calling(deleting), answering("Changes are off.")]
    agent = Agent(provider=Scripted(replies=replies), tools=[lock, delete])

    run = await agent.run("Lock, then delete a.txt.", kernel=kernel)

    refused = ToolResult(call_id="2", content=[Text(text=Approvals.refused)], is_error=True)
    assert run.added[2].parts == [ToolResult(call_id="1", content=[Text(text="Locked.")])]
    assert run.added[4].parts == [refused]
