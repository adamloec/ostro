"""MCP servers of both protocol eras, over stdio and over HTTP, and their tools in an agent.

The stdio tests run ``mcp_server.py`` beside this file. The HTTP tests answer from a handler
that plays a server, in JSON or as an event stream.
"""

import json
import sys
from pathlib import Path

import httpx2
import pytest

from ostro import Agent, tool
from ostro.lib.exceptions import MCPError
from ostro.mcp import HttpServer, StdioServer
from ostro.messages import File, Message, Role, StopReason, Text, ToolCall, ToolResult
from tests.scripted import Scripted


@pytest.fixture(params=["modern", "legacy"])
def command(request) -> list[str]:
    """The command that runs the stdio test server, in each protocol era."""
    script = str(Path(__file__).parent / "mcp_server.py")
    return [sys.executable, script, *(["--modern"] if request.param == "modern" else [])]


@pytest.fixture
async def server(command):
    """An open stdio server of each protocol era."""
    async with StdioServer(command=command, probe_seconds=2) as opened:
        yield opened


@tool
async def double(n: int) -> str:
    """Double a number."""
    return str(n * 2)


def adding() -> Scripted:
    """Return a provider that has the agent add 2 and 3 over MCP, then answer, run after run."""
    call = ToolCall(id="1", name="add", arguments='{"a": 2, "b": 3}')
    asking = Message(role=Role.ASSISTANT, parts=[call], stop=StopReason.TOOL_CALLS)
    answer = Message(role=Role.ASSISTANT, parts=[Text(text="5.")], stop=StopReason.END_TURN)
    return Scripted(replies=[asking, answer] * 2)


def http_server(modern: bool, streaming: bool, seen: list[httpx2.Request]):
    """Return a transport handler playing an HTTP MCP server of one era."""

    def handle(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        message = json.loads(request.content)
        if "id" not in message:
            return httpx2.Response(202)
        method = message["method"]
        if method == "server/discover" and not modern:
            return httpx2.Response(404, text="Not Found")
        if method == "server/discover":
            result = {"supportedVersions": ["2026-07-28"]}
        elif method == "initialize":
            result = {"protocolVersion": "2025-11-25", "capabilities": {"tools": {}}}
        elif method == "tools/list":
            result = {"tools": [{"name": "echo", "description": "Say it back."}]}
        else:
            said = message["params"]["arguments"]["words"]
            result = {"content": [{"type": "text", "text": said}]}
        reply = {"jsonrpc": "2.0", "id": message["id"], "result": result}
        session = {} if modern else {"mcp-session-id": "s-1"}
        if streaming:
            notice = json.dumps({"jsonrpc": "2.0", "method": "notifications/progress"})
            body = f"data: {notice}\n\ndata: {json.dumps(reply)}\n\n"
            return httpx2.Response(
                200, text=body, headers={"content-type": "text/event-stream", **session},
            )
        return httpx2.Response(200, json=reply, headers=session)

    return handle


async def test_a_server_lists_every_page_of_tools(server):
    tools = await server.tools()

    assert [tool.name for tool in tools] == ["add", "fail", "picture"]
    assert [tool.reads_only for tool in tools] == [True, False, False]
    assert tools[0].spec.parameters["required"] == ["a", "b"]
    assert tools[1].spec.parameters == {"type": "object", "properties": {}}


async def test_a_tool_calls_the_server_and_returns_its_content(server):
    add, _, picture = await server.tools()

    total = await add.run(ToolCall(id="1", name="add", arguments='{"a": 2, "b": 3}'))
    image = await picture.run(ToolCall(id="2", name="picture"))

    assert total == ToolResult(call_id="1", content=[Text(text="5")])
    assert image.content == [File(media_type="image/png", data=b"\x89PNG")]


async def test_a_tools_error_comes_back_for_the_model_to_read(server):
    _, fail, _ = await server.tools()

    result = await fail.run(ToolCall(id="1", name="fail"))

    assert result == ToolResult(
        call_id="1", content=[Text(text="MCPError: It broke.")], is_error=True,
    )


async def test_an_unknown_method_raises(server):
    with pytest.raises(MCPError, match="prompts/list failed: Method not found"):
        await server.request("prompts/list")


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("modern", [True, False])
async def test_an_http_server_of_either_era_answers_in_json_or_a_stream(modern, streaming):
    seen: list[httpx2.Request] = []
    transport = httpx2.MockTransport(http_server(modern, streaming, seen))
    server = HttpServer(url="http://mcp.test/mcp", headers={"authorization": "Bearer t"})

    async with httpx2.AsyncClient(transport=transport) as client:
        server.open(client)
        async with server:
            (echo,) = await server.tools()
            result = await echo.run(ToolCall(id="1", name="echo", arguments='{"words": "hi"}'))

    call = seen[-1]
    assert result.content == [Text(text="hi")]
    assert call.headers["authorization"] == "Bearer t"
    assert call.headers["mcp-method"] == "tools/call" and call.headers["mcp-name"] == "echo"
    if modern:
        assert call.headers["mcp-protocol-version"] == "2026-07-28"
        stated = json.loads(call.content)["params"]["_meta"]
        assert stated["io.modelcontextprotocol/protocolVersion"] == "2026-07-28"
    else:
        assert call.headers["mcp-protocol-version"] == "2025-11-25"
        assert call.headers["mcp-session-id"] == "s-1"
        assert "_meta" not in json.loads(call.content)["params"]


async def test_an_http_server_opens_again_after_it_closes():
    seen: list[httpx2.Request] = []
    transport = httpx2.MockTransport(http_server(False, False, seen))
    server = HttpServer(url="http://mcp.test/mcp")

    async with httpx2.AsyncClient(transport=transport) as client:
        server.open(client)
        async with server:
            await server.tools()
        async with server:
            await server.tools()

    reopening = [request for request in seen if b'"initialize"' in request.content][1]
    assert "mcp-session-id" not in reopening.headers


async def test_an_agent_opens_a_server_in_its_tools_for_each_run(command):
    provider = adding()
    server = StdioServer(command=command, probe_seconds=2)
    agent = Agent(provider=provider, tools=[double, server])

    run = await agent.run("What is 2 + 3?")

    assert agent.tools[1] is server
    offered = provider.prompts[0].tools
    assert [spec.name for spec in offered] == ["double", "add", "fail", "picture"]
    assert run.added[2].parts == [ToolResult(call_id="1", content=[Text(text="5")])]
    assert run.text == "5."
    assert server._process is not None and server._process.returncode is not None


async def test_a_server_opened_by_the_caller_stays_open_across_runs(server):
    agent = Agent(provider=adding(), tools=[server])
    process = server._process

    first = await agent.run("What is 2 + 3?")
    second = await agent.run("And again?")

    assert first.text == second.text == "5."
    assert server._process is process
    assert process is not None and process.returncode is None
