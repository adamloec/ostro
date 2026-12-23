"""Approvals: a tool call runs only as the mode allows, and the mode can change at any time."""

import pytest

from ostro import Agent, RunTool, Text, ToolCall, ToolResult, tool
from ostro.plugins.tools import ApprovalMode, Approvals
from ostro.testing import Scripted, answering, calling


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


@tool(acts_on="path", edits=True)
async def write(path: str) -> str:
    """Write a file."""
    return f"Wrote {path}."


@tool(acts_on="command")
async def run(command: str) -> str:
    """Run a command."""
    return "Ran."


@pytest.mark.parametrize(
    ("path", "asked"),
    [
        ("src/a.py", False),
        ("{root}/a.py", False),
        ("../a.py", True),
        ("away/a.py", True),
        (".git/hooks/pre-commit", True),
        ("", True),
    ],
)
async def test_edit_mode_reviews_all_but_changes_to_files_in_its_folder(
    kernel, tmp_path, path, asked,
):
    root = tmp_path / "shop"
    root.mkdir()
    (root / "away").symlink_to(tmp_path)
    reviewed = []

    async def note(event: RunTool) -> str | None:
        reviewed.append(event.call.name)
        return None

    await kernel.load(Approvals(mode=ApprovalMode.EDIT, root=root, review=note))
    path = path.replace("{root}", str(root))
    writing = ToolCall(id="1", name="write", arguments=f'{{"path": "{path}"}}')
    running = ToolCall(id="2", name="run", arguments='{"command": "ls"}')
    replies = [calling(writing), calling(running), answering("Done.")]

    await Agent(provider=Scripted(replies=replies), tools=[write, run]).run("Go.", kernel=kernel)

    assert reviewed == ["write", "run"] if asked else ["run"]


async def test_edit_mode_with_no_folder_reviews_every_change(kernel):
    approvals = await kernel.load(Approvals(mode=ApprovalMode.EDIT))
    writing = ToolCall(id="1", name="write", arguments='{"path": "a.py"}')
    replies = [calling(writing), answering("I could not.")]

    ran = await Agent(provider=Scripted(replies=replies), tools=[write]).run("Go.", kernel=kernel)

    assert ran.added[2].parts[0].content[0].text == approvals.refused


async def test_a_call_that_is_allowed_from_now_on_runs_again_and_no_other_does(kernel):
    reviewed = []

    async def always(event: RunTool) -> str | None:
        reviewed.append(event.call.arguments)
        approvals.allow(event)
        return None

    approvals = await kernel.load(Approvals(review=always))
    listing, removing = '{"command": "ls"}', '{"command": "rm a.py"}'
    given = [listing, listing, removing, "not json"]
    calls = [ToolCall(id=str(at), name="run", arguments=said) for at, said in enumerate(given)]
    replies = [*(calling(call) for call in calls), answering("Done.")]

    await Agent(provider=Scripted(replies=replies), tools=[run]).run("Go.", kernel=kernel)

    assert reviewed == [listing, removing, "not json"]
    assert approvals.allowed == ["run(ls)", "run(rm a.py)", "run()"]
