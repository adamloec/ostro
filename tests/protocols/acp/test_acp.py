"""The ACP client, against ``acp_agent.py`` beside this file: a program that speaks it for real."""

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

from ostro import File, Text, ToolCall, ToolResult
from ostro.lib.exceptions import ACPError
from ostro.protocols.acp import ACPConnection, Toolset
from ostro.providers import ToolSpec

agent = [sys.executable, str(Path(__file__).parent / "acp_agent.py")]


class Heard(list[str]):
    """The text of every update, in the order it was heard."""

    def hear(self, session: str, update: Any) -> None:
        assert session == "s1"
        self.append(update.content.text)


@pytest.fixture
def heard() -> Heard:
    return Heard()


@pytest.fixture
async def program(heard, tmp_path):
    async with ACPConnection(agent, root=tmp_path, hear=heard.hear) as opened:
        yield opened


def text(said: str) -> list[Text]:
    return [Text(text=said)]


async def test_everything_a_prompt_said_is_heard_in_order_before_it_returns(program, heard):
    session = await program.new()

    assert await program.prompt(session, text("count")) == "end_turn"

    assert heard == [str(number) for number in range(200)]


async def test_a_session_opens_in_the_programs_folder_with_what_only_it_understands(
    heard, tmp_path,
):
    env = {"SHOP": "open"}
    async with ACPConnection(agent, root=tmp_path, hear=heard.hear, env=env) as program:
        await program.prompt(await program.new(claude={"model": "opus"}), text("opened"))

    said = json.loads(heard[0])
    assert said["opened"] == {
        "cwd": str(tmp_path.resolve()), "mcpServers": [], "_meta": {"claude": {"model": "opus"}},
    }
    assert said["env"] == "open" and os.path.samefile(said["in"], tmp_path)


async def test_a_saved_session_goes_on_and_one_that_is_gone_says_so(program, heard):
    await program.resume("s1")
    assert await program.prompt("s1", text("count")) == "end_turn"

    with pytest.raises(ACPError, match="failed session/resume: Not found") as gone:
        await program.resume("s2")
    assert gone.value.context == {"method": "session/resume", "code": -32002}


async def test_a_program_lists_and_calls_the_tools_it_is_given(heard, tmp_path):
    called = []

    async def call(call: ToolCall, meta: dict[str, Any]) -> ToolResult:
        called.append((call, meta))
        content = [Text(text="shipped"), File(media_type="image/png", data=b"png")]
        return ToolResult(call_id=call.id, content=content, is_error=call.name == "nobody")

    looks = ToolSpec(name="look_up", description="Looks up an order.", reads_only=True)
    shop = Toolset("shop", lambda: [looks], call)
    async with ACPConnection(agent, root=tmp_path, hear=heard.hear, toolsets=[shop]) as program:
        await program.prompt(await program.new(), text("tools"))

    found, listed, done, failed, unknown, elsewhere = json.loads(heard[0])
    assert found["result"]["supportedVersions"] == ["2026-07-28"]
    assert listed["result"]["tools"] == [{
        "name": "look_up",
        "description": "Looks up an order.",
        "inputSchema": looks.parameters,
        "annotations": {"readOnlyHint": True},
    }]
    assert done["result"] == {
        "resultType": "complete",
        "content": [
            {"type": "text", "text": "shipped"},
            {"type": "image", "data": "cG5n", "mimeType": "image/png"},
        ],
        "isError": False,
    }
    assert failed["result"]["isError"]
    assert unknown["error"]["code"] == -32601 and elsewhere["error"]["code"] == -32602
    (first, meta), (second, _) = called
    assert first == ToolCall(id="t1", name="look_up", arguments='{"order": "A7"}')
    assert meta == {"use": "u1"} and second.id.startswith("r")


async def test_a_prompt_holds_files_as_well_as_text(program, heard):
    said = [
        File(media_type="image/png", data=b"png"),
        File(media_type="application/pdf", data=b"pdf", name="an invoice.pdf"),
        File(media_type="text/csv", data=b"a,b", name="rows.csv"),
        File(media_type="application/pdf", url="https://example.com/a.pdf"),
    ]

    await program.prompt(await program.new(), said)

    image, invoice, rows, link = json.loads(heard[0])
    assert image == {"type": "image", "data": "cG5n", "mimeType": "image/png"}
    assert invoice["resource"] == {
        "uri": "file:///an%20invoice.pdf", "blob": "cGRm", "mimeType": "application/pdf",
    }
    assert rows == {"type": "text", "text": "rows.csv:\n\na,b"}
    assert link["type"] == "resource_link" and link["uri"] == "https://example.com/a.pdf"


async def test_a_permission_is_refused_and_files_are_not_offered(program, heard):
    session = await program.new()

    await program.prompt(session, text("permission"))
    await program.prompt(session, text("files"))

    refused, called_off = json.loads(heard[0])
    assert refused == {"outcome": "selected", "optionId": "no"}
    assert called_off == {"outcome": "cancelled"}
    assert json.loads(heard[1])["code"] == -32601


async def test_a_prompt_that_is_cancelled_returns(program, heard):
    asking = asyncio.create_task(program.prompt(await program.new(), text("wait")))
    async with asyncio.timeout(10):
        while not heard:
            await asyncio.sleep(0.01)
        await program.cancel("s1")
        assert await asking == "cancelled"


async def test_a_session_works_in_a_mode_the_program_has(program):
    session = await program.new()

    await program.mode(session, "careful")
    with pytest.raises(ACPError, match="failed session/set_mode"):
        await program.mode(session, "careless")


async def test_a_notice_only_the_program_sends_is_passed_on(heard, tmp_path):
    told = []

    def notice(method: str, params: dict[str, Any]) -> None:
        told.append((method, params))

    async with ACPConnection(agent, root=tmp_path, hear=heard.hear, notice=notice) as program:
        await program.prompt(await program.new(), text("news"))

    assert told == [("shop/news", {"open": True})]


async def test_a_notice_ostro_has_no_use_for_is_left_out(program, heard, caplog):
    await program.prompt(await program.new(), text("news"))

    assert heard == ["told"] and not caplog.records


async def test_a_program_that_writes_much_to_its_error_output_is_not_held_up(program, heard):
    async with asyncio.timeout(10):
        await program.prompt(await program.new(), text("noise"))

    assert heard == ["quiet"]


async def test_a_program_that_ends_fails_the_prompt_it_was_answering_and_any_after(program, heard):
    session = await program.new()

    with pytest.raises(ACPError, match="ended before it answered session/prompt") as ended:
        await program.prompt(session, text("die"))
    assert ended.value.context["logged"] == "out of paper\n"
    with pytest.raises(ACPError, match="ended before it answered session/prompt"):
        await program.prompt(session, text("count"))

    assert heard == ["last words"]


@pytest.mark.parametrize(
    ("command", "why"),
    [
        (["no-such-agent"], "could not be started"),
        ([*agent, "--old"], "speaks version 99"),
        ([*agent, "--plain"], "takes no tools"),
        ([sys.executable, "-c", ""], "ended before it answered initialize"),
    ],
)
async def test_a_program_that_cannot_be_used_says_why(command, why, tmp_path, heard):
    async def call(call: ToolCall, meta: dict[str, Any]) -> ToolResult:
        raise AssertionError("It was called")

    shop = Toolset("shop", list, call)
    with pytest.raises(ACPError, match=why):
        async with ACPConnection(command, root=tmp_path, hear=heard.hear, toolsets=[shop]):
            pass
