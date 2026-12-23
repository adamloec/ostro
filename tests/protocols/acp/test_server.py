"""Ostro's agents served over ACP by ``served.py`` beside this file, to the library's client."""

import asyncio
import base64
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import acp
import pytest
from acp import schema

script = str(Path(__file__).parent / "served.py")


class Editor:
    """The program at the other end: it keeps what it is shown, and answers what it is asked."""

    def __init__(self) -> None:
        self.shown: list[Any] = []
        self.asked: list[Any] = []
        self.choice: str | None = "allow_once"
        self.heard = asyncio.Event()

    def on_connect(self, agent: Any) -> None:
        self.agent = agent

    async def session_update(self, session_id: str, update: Any, **_: Any) -> None:
        self.shown.append(update)
        self.heard.set()

    async def request_permission(self, session_id, tool_call, options, **_: Any):
        self.asked.append(tool_call)
        self.heard.set()
        if self.choice is None:
            await asyncio.Event().wait()
        assert self.choice in [option.option_id for option in options]
        outcome = schema.AllowedOutcome(option_id=self.choice)
        return schema.RequestPermissionResponse(outcome=outcome)

    def said(self, kind: type = schema.AgentMessageChunk) -> str:
        return "".join(one.content.text for one in self.shown if isinstance(one, kind))

    def of(self, kind: type) -> list[Any]:
        return [one for one in self.shown if isinstance(one, kind)]


@pytest.fixture
def editor() -> Editor:
    return Editor()


@asynccontextmanager
async def serving(editor: Editor, *arguments: str):
    async with acp.spawn_agent_process(editor, sys.executable, script, *arguments) as (agent, _):
        editor.able = await agent.initialize(protocol_version=acp.PROTOCOL_VERSION)
        yield agent


def text(said: str) -> list[Any]:
    return [schema.TextContentBlock(type="text", text=said)]


async def test_a_prompt_is_answered_as_it_is_written_and_the_conversation_goes_on(
    editor, tmp_path,
):
    async with serving(editor) as agent:
        session = (await agent.new_session(cwd=str(tmp_path), mcp_servers=[])).session_id
        done = await agent.prompt(session_id=session, prompt=text("hello"))
        first = editor.said()
        await agent.prompt(session_id=session, prompt=text("all"))

    assert editor.able.agent_info.name == "scribe"
    assert not editor.able.agent_capabilities.load_session
    assert done.stop_reason == "end_turn" and first == "hello"
    assert editor.said().endswith(f"Work in {tmp_path}. | hello | hello | all")
    used = editor.of(schema.UsageUpdate)[0]
    assert (used.used, used.size, used.cost.currency) == (100, 1000, "USD")
    assert used.cost.amount == pytest.approx(100 / 1_000_000)


async def test_thinking_and_why_a_reply_ended_early_are_told(editor, tmp_path):
    async with serving(editor) as agent:
        session = (await agent.new_session(cwd=str(tmp_path))).session_id
        done = await agent.prompt(session_id=session, prompt=text("think"))

    assert done.stop_reason == "max_tokens"
    assert editor.said(schema.AgentThoughtChunk) == "Hm." and editor.said() == "So."


@pytest.mark.parametrize(
    ("choice", "asked", "status", "read"),
    [
        ("allow_once", 2, "completed", "Wrote a."),
        ("allow_always", 1, "completed", "Wrote a."),
        ("reject_once", 2, "failed", "The user did not allow it."),
    ],
)
async def test_the_user_decides_on_a_tool_call(editor, tmp_path, choice, asked, status, read):
    editor.choice = choice
    async with serving(editor) as agent:
        session = (await agent.new_session(cwd=str(tmp_path))).session_id
        await agent.prompt(session_id=session, prompt=text("write a"))
        await agent.prompt(session_id=session, prompt=text("write b"))

    call, _ = editor.of(schema.ToolCallStart)
    assert (call.title, call.raw_input, call.kind) == ("write", {"text": "a"}, "other")
    assert len(editor.asked) == asked and editor.asked[0].tool_call_id == call.tool_call_id
    result = editor.of(schema.ToolCallProgress)[0]
    assert (result.tool_call_id, result.status) == (call.tool_call_id, status)
    assert result.content[0].content.text == read
    assert editor.said().startswith(read)


@pytest.mark.parametrize("doing", ["wait", "write a"])
async def test_cancelling_stops_a_tool_or_a_question_and_the_session_goes_on(
    editor, tmp_path, doing,
):
    editor.choice = None
    async with asyncio.timeout(10), serving(editor) as agent:
        session = (await agent.new_session(cwd=str(tmp_path))).session_id
        going = asyncio.create_task(agent.prompt(session_id=session, prompt=text(doing)))
        while not (editor.asked if doing != "wait" else editor.of(schema.ToolCallStart)):
            editor.heard.clear()
            await editor.heard.wait()
        await agent.cancel(session_id=session)
        assert (await going).stop_reason == "cancelled"
        assert editor.of(schema.ToolCallProgress)[0].status == "failed"
        assert (await agent.prompt(session_id=session, prompt=text("on"))).stop_reason == "end_turn"


async def test_a_prompt_sent_while_a_run_goes_joins_it(editor, tmp_path):
    editor.choice = None
    async with asyncio.timeout(10), serving(editor) as agent:
        session = (await agent.new_session(cwd=str(tmp_path))).session_id
        first = asyncio.create_task(agent.prompt(session_id=session, prompt=text("wait")))
        while not editor.of(schema.ToolCallStart):
            editor.heard.clear()
            await editor.heard.wait()
        second = asyncio.create_task(agent.prompt(session_id=session, prompt=text("too")))
        await asyncio.sleep(0.1)
        await agent.cancel(session_id=session)

        assert [(await one).stop_reason for one in (first, second)] == ["cancelled"] * 2
        await agent.prompt(session_id=session, prompt=text("all"))
    assert "too | all" in editor.said()


async def test_a_kept_session_is_shown_again_and_goes_on_in_another_process(editor, tmp_path):
    kept = str(tmp_path / "kept")
    async with serving(editor, kept) as agent:
        assert editor.able.agent_capabilities.load_session
        session = (await agent.new_session(cwd=str(tmp_path))).session_id
        await agent.prompt(session_id=session, prompt=text("write a"))
    editor.shown.clear()

    async with serving(editor, kept) as agent:
        await agent.load_session(session_id=session, cwd=str(tmp_path))
        again = [type(one).__name__ for one in editor.shown]
        editor.shown.clear()
        await agent.resume_session(session_id=session, cwd=str(tmp_path))
        assert not editor.shown
        await agent.prompt(session_id=session, prompt=text("all"))
        with pytest.raises(acp.RequestError, match="Resource not found"):
            await agent.load_session(session_id="acp-gone", cwd=str(tmp_path))

    assert again == ["UserMessageChunk", "ToolCallStart", "ToolCallProgress", "AgentMessageChunk"]
    assert "write a" in editor.said()


async def test_a_failed_run_says_why_and_the_session_goes_on(editor, tmp_path):
    async with serving(editor) as agent:
        session = (await agent.new_session(cwd=str(tmp_path))).session_id
        with pytest.raises(acp.RequestError, match="The model is down"):
            await agent.prompt(session_id=session, prompt=text("break"))
        await agent.prompt(session_id=session, prompt=text("on"))
        await agent.close_session(session_id=session)
        with pytest.raises(acp.RequestError, match="Resource not found"):
            await agent.prompt(session_id=session, prompt=text("on"))

    assert editor.said() == "on"


async def test_a_session_takes_the_users_mcp_servers_and_files(editor, tmp_path):
    server = schema.McpServerStdio(
        name="sums", command=sys.executable, env=[],
        args=[str(Path(__file__).parents[1] / "mcp" / "mcp_server.py"), "--modern"],
    )
    notes = schema.TextResourceContents(uri="file:///a.py", text="x = 1")
    async with serving(editor) as agent:
        opened = await agent.new_session(cwd=str(tmp_path), mcp_servers=[server])
        await agent.prompt(session_id=opened.session_id, prompt=text("tools"))
        await agent.prompt(session_id=opened.session_id, prompt=[
            schema.EmbeddedResourceContentBlock(type="resource", resource=notes),
            schema.ResourceContentBlock(type="resource_link", name="b.py", uri="file:///b.py"),
            schema.ImageContentBlock(
                type="image", mime_type="image/png", data=base64.b64encode(b"png").decode(),
            ),
        ])

    assert editor.said() == "write wait add fail picturefile:///a.py:\n\nx = 1[b.py](file:///b.py)"


async def test_a_program_that_leaves_in_the_midst_of_a_run_leaves_nothing_behind(editor, tmp_path):
    spawned = acp.spawn_agent_process(editor, sys.executable, script)
    async with asyncio.timeout(10):
        agent, process = await spawned.__aenter__()
        await agent.initialize(protocol_version=acp.PROTOCOL_VERSION)
        session = (await agent.new_session(cwd=str(tmp_path))).session_id
        going = asyncio.create_task(agent.prompt(session_id=session, prompt=text("wait")))
        while not editor.of(schema.ToolCallStart):
            editor.heard.clear()
            await editor.heard.wait()
        process.stdin.close()
        assert await process.wait() == 0
    await asyncio.gather(going, return_exceptions=True)
    await spawned.__aexit__(None, None, None)
