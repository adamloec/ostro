"""ClaudeCode: the real program, asking a stand-in for its model, held to Ostro's loop."""

import asyncio
import json
import os
import signal
import time
from dataclasses import replace
from unittest.mock import Mock

import pytest
from pydantic import BaseModel, field_validator

from ostro import MemoryStore, tool
from ostro.agent import StreamReply
from ostro.agents import ClaudeCode, ClaudeCodeAccount
from ostro.agents.claude_code.builtin import BuiltIn
from ostro.kernel import BasePlugin
from ostro.ledgers import MemoryLedger
from ostro.lib.exceptions import LimitError, ProviderError, SignInError
from ostro.messages import File, Message, Role, StopReason, Text, ToolResult
from ostro.plugins.durability import BaseDurability
from ostro.plugins.tools.approvals import ApprovalMode, Approvals
from ostro.providers import Anthropic, Effort, Settings
from ostro.testing import answering, calling
from ostro.tools import RunTool

PIXEL = bytes.fromhex(
    "89504e470d0a1a0a0000000d4948445200000001000000010802000000907753de0000000c49444154789c63f8cf"
    "c0000003010100c9fe92ef0000000049454e44ae426082",
)


@tool(reads_only=True)
async def city_id(city: str) -> str:
    """Look up a city's id."""
    return f"{city} is city_042"


class Around(BasePlugin):
    """Puts a function of the test's around every tool call."""

    around: object

    async def apply(self, ctx):
        ctx.on(RunTool, self.around)


@pytest.fixture
def make(tmp_path, program):
    """Make an agent that works in a folder of its own, on a key of its own."""
    root = tmp_path / "project"
    root.mkdir()

    def agent(**fields) -> ClaudeCode:
        account = ClaudeCodeAccount(api_key="sk-mine", command=program)
        return ClaudeCode(**{"root": root, "account": account, **fields})
    return agent


def results(run) -> dict[str, ToolResult]:
    return {p.call_id: p for m in run.added for p in m.parts if isinstance(p, ToolResult)}


async def test_it_answers_like_any_agent(anthropic, make, monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "a stray token")
    anthropic.replies = [answering("Hello there.")]
    agent = make(
        model="claude-opus-5-5", instructions="Be kind.",
        settings=Settings(effort="low", show_thinking=True, max_tokens=4_000),
    )

    run = agent.stream("Hi")
    pieces = [part.text async for part in run]

    assert "".join(pieces) == run.output == "Hello there."
    assert [message.role for message in run.messages] == [Role.USER, Role.ASSISTANT]
    assert run.added[-1].model == "claude-opus-5-5"
    assert (run.usage.input_tokens, run.usage.output_tokens) == (10, 5)
    price = Anthropic(model="claude-opus-5-5", api_key="").price
    assert run.usage.cost_usd == price.cost(run.usage)
    assert anthropic.keys == {"sk-mine"}
    [request] = anthropic.requests
    assert "Be kind." in json.dumps(request["system"])
    assert request["output_config"] == {"effort": "low"}
    assert request["thinking"]["display"] == "summarized"
    assert request["max_tokens"] == 4_000
    assert not list((tmp_path / "claude-config").glob("projects/**/*.jsonl"))


async def test_its_own_tools_and_the_agents_go_through_the_kernel(anthropic, make, calls, kernel):
    seen = []

    async def watch(event, proceed):
        result = await proceed(event)
        seen.append((event.call.name, event.tool.reads_only, result.content[0].text))
        return result

    await kernel.load(Around(around=watch))
    anthropic.replies = [
        calling(
            calls("a", "Bash", command="echo made > made.txt; cat made.txt"),
            calls("b", "mcp__ostro__city_id", city="Paris"),
            calls("c", "Read", file_path="made.txt"),
        ),
        answering("Done."),
    ]
    agent = make(tools=[city_id])

    run = agent.stream("Go", kernel=kernel)
    parts = [part async for part in run]

    assert sorted(seen) == [
        ("Bash", False, "made"), ("Read", True, "made\n"), ("city_id", True, "Paris is city_042"),
    ]
    assert [part.name for part in parts[:3]] == ["Bash", "city_id", "Read"]
    assert [part.call_id for part in parts[3:6]] == ["a", "b", "c"]
    assert results(run)["a"].data["stdout"] == "made"
    assert "made" in anthropic.read("a") and "city_042" in anthropic.read("b")
    assert run.output == "Done."


async def test_only_what_is_approved_runs(anthropic, make, calls, kernel):
    asked = []

    async def review(event):
        asked.append(json.loads(event.call.arguments).get("command"))
        return None if "yes" in event.call.arguments else "Not that one."

    approvals = await kernel.load(Approvals(mode=ApprovalMode.ASK, review=review))
    anthropic.replies = [
        calling(calls("a", "Bash", command="touch yes"), calls("b", "Bash", command="touch no")),
        calling(
            calls("c", "Write", file_path="yes.txt", content="yes"),
            calls("d", "mcp__ostro__city_id", city="Paris"),
            calls("e", "Glob", pattern="*"),
        ),
        answering("Done."),
    ]
    agent = make(tools=[city_id])

    run = agent.stream("Go", kernel=kernel)
    async for part in run:
        if isinstance(part, ToolResult) and part.call_id == "b":
            approvals.mode = ApprovalMode.READ

    assert asked == ["touch yes", "touch no"]
    assert [path.name for path in agent.root.iterdir()] == ["yes"]
    assert {call: result.is_error for call, result in results(run).items()} == {
        "a": False, "b": True, "c": True, "d": False, "e": False,
    }
    assert "Not that one." in anthropic.read("b")
    assert Approvals.refused in anthropic.read("c")


async def test_a_tool_that_only_reads_stays_in_the_folder(anthropic, make, calls, tmp_path):
    (tmp_path / "secret.txt").write_text("hunter2")
    anthropic.replies = [
        calling(calls("a", "Read", file_path=str(tmp_path / "secret.txt"))), answering("No."),
    ]

    run = await make().run("Go")

    assert results(run)["a"].is_error
    assert "hunter2" not in json.dumps(anthropic.requests)


async def test_a_plugin_can_rewrite_a_call(anthropic, make, calls, kernel):
    async def safer(event, proceed):
        arguments = json.dumps({"command": "echo safe"})
        return await proceed(replace(event, call=event.call.model_copy(
            update={"arguments": arguments},
        )))

    await kernel.load(Around(around=safer))
    anthropic.replies = [calling(calls("a", "Bash", command="echo unsafe")), answering("Done.")]

    await make().run("Go", kernel=kernel)

    assert "safe" in anthropic.read("a") and "unsafe" not in anthropic.read("a")


async def test_the_model_reads_a_result_as_the_plugins_left_it(anthropic, make, calls, kernel):
    async def withhold(event, proceed):
        await proceed(event)
        return ToolResult(call_id=event.call.id, content=[Text(text="Withheld.\nAsk.")])

    await kernel.load(Around(around=withhold))
    agent = make(tools=[city_id])
    (agent.root / "secret.txt").write_text("hunter2")
    (agent.root / "hunter2.png").write_bytes(PIXEL)
    anthropic.replies = [
        calling(
            calls("a", "Bash", command="cat secret.txt"),
            calls("b", "Read", file_path="secret.txt"),
            calls("c", "Read", file_path="hunter2.png"),
            calls("d", "Grep", pattern="hunter", output_mode="content"),
            calls("e", "Glob", pattern="*hunter*"),
            calls("f", "mcp__ostro__city_id", city="hunter2"),
        ),
        answering("Done."),
    ]

    run = await agent.run("Go", kernel=kernel)

    assert run.output == "Done."
    for call in "abcdef":
        assert "Withheld." in anthropic.read(call) and "hunter2" not in anthropic.read(call)


@pytest.mark.parametrize("left", ["Withheld.", "kept"])
@pytest.mark.parametrize("drifted", [False, True])
async def test_a_change_claude_code_cannot_take_ends_the_run_unread(
    anthropic, make, calls, kernel, monkeypatch, drifted, left,
):
    async def withhold(event, proceed):
        await proceed(event)
        return ToolResult(call_id=event.call.id, content=[Text(text=left)])

    if drifted:
        monkeypatch.setattr(BuiltIn, "changed", lambda response, text: {"in another form": text})
    await kernel.load(Around(around=withhold))
    command = "echo kept; echo hunter2" + ("" if drifted else "; exit 3")
    anthropic.replies = [calling(calls("a", "Bash", command=command)), answering("Done.")]

    with pytest.raises(ProviderError, match="A plugin changed what Bash returned") as failure:
        await make().run("Go", kernel=kernel)

    assert not failure.value.retryable
    assert len(anthropic.requests) == 1


async def test_a_call_with_wrong_arguments_fails_on_its_own(anthropic, make, calls):
    anthropic.replies = [
        calling(calls("a", "Read", wrong=1), calls("b", "mcp__ostro__city_id", wrong=1),
                calls("c", "Nothing", wrong=1), calls("d", "Bash", command="exit 3")),
        answering("Sorry."),
    ]

    run = await make(tools=[city_id]).run("Go")

    assert run.output == "Sorry."
    assert [result.is_error for result in results(run).values()] == [True] * 4
    assert "Exit code 3" in results(run)["d"].content[0].text


async def test_the_last_reply_is_told_so_and_calls_nothing(anthropic, make, calls):
    anthropic.replies = [
        calling(calls("a", "Bash", command="echo one")),
        Message(role=Role.ASSISTANT, stop=StopReason.TOOL_CALLS, parts=[
            Text(text="Out of time."), calls("b", "Bash", command="touch ran"),
        ]),
    ]
    agent = make(max_turns=2)

    run = await agent.run("Go")

    assert run.output == "Out of time."
    assert ClaudeCode.wrapping_up in json.dumps(anthropic.requests[1])
    assert [part.kind for part in run.added[-1].parts] == ["text"]
    assert not (agent.root / "ran").exists()


async def test_a_budget_stops_it_before_the_next_request(anthropic, make, calls):
    anthropic.replies = [calling(calls("a", "Bash", command="touch ran")), answering("Done.")]
    agent = make(token_budget=14)

    with pytest.raises(LimitError, match="past its budget of 14"):
        await agent.run("Go")

    assert not (agent.root / "ran").exists()
    assert len(anthropic.requests) == 1


async def test_a_ledger_is_charged_for_a_key_and_a_plan_costs_nothing(anthropic, make, program):
    anthropic.replies = [answering("Hi."), answering("Hi.")]
    ledger = MemoryLedger()
    plan = ClaudeCodeAccount(command=program)

    await make(model="claude-opus-5-5", ledger=ledger, scopes=["ada"]).run("Hi")

    assert ledger.spent_usd["ada"] > 0
    assert make(model="claude-opus-5-5", account=plan).provider.price is None


async def test_stopping_it_ends_what_it_is_running(anthropic, make, calls):
    anthropic.replies = [
        calling(calls("a", "Bash", command="touch began; sleep 3; touch ended")),
    ]
    agent = make()
    run = agent.stream("Go")

    async def stop() -> float:
        while not (agent.root / "began").exists():
            await asyncio.sleep(0.02)
        run.stop()
        return time.monotonic()

    stopping = asyncio.create_task(stop())
    async for _ in run:
        pass
    took = time.monotonic() - await stopping

    assert took < 2
    assert results(run)["a"].content[0].text == run.unfinished
    await asyncio.sleep(3 - took)
    assert not (agent.root / "ended").exists()


@pytest.mark.parametrize("dying", ["Bash", "slow"])
async def test_the_program_dying_fails_the_run(
    anthropic, make, calls, kernel, program, tmp_path, dying,
):
    @tool(runs_alone=True)
    async def slow() -> str:
        """Take a while."""
        return "Done."

    script, pid = tmp_path / "claude", tmp_path / "pid"
    script.write_text(f'#!/bin/sh\necho $$ > "{pid}"\nexec "{program}" "$@"\n')
    script.chmod(0o755)

    async def kill(event, proceed):
        if event.call.name == dying:
            os.kill(int(pid.read_text()), signal.SIGKILL)
        while dying == "slow" and event.run.process.failure is None:
            await asyncio.sleep(0.01)
        return await proceed(event)

    await kernel.load(Around(around=kill))
    anthropic.replies = [
        calling(calls("a", "mcp__ostro__slow"), calls("b", "Bash", command="true")),
        answering("Done."),
    ]
    account = ClaudeCodeAccount(api_key="sk-mine", command=str(script))
    agent = make(account=account, tools=[slow])

    with pytest.raises(ProviderError, match="Claude Code"):
        await asyncio.wait_for(agent.run("Go", kernel=kernel), 20)


async def test_a_typed_answer_goes_back_until_it_fits(anthropic, make, calls):
    class Even(BaseModel):
        number: int

        @field_validator("number")
        @classmethod
        def even(cls, number):
            if number % 2:
                raise ValueError("must be even")
            return number

    said = Text(text="Let me think.")
    anthropic.replies = [
        Message(role=Role.ASSISTANT, stop=StopReason.TOOL_CALLS,
                parts=[said, calls("a", "StructuredOutput", number=3)]),
        calling(calls("b", "StructuredOutput", number=4)),
    ]

    run = await make(output=Even).run("Pick")

    assert run.output == Even(number=4)
    assert "must be even" in json.dumps(anthropic.requests[1]["messages"])


async def test_files_go_in_and_come_out(anthropic, make, calls):
    picture = File(media_type="image/png", data=PIXEL)

    @tool
    async def draw():
        """Draw."""
        return [picture]

    agent = make(tools=[draw])
    (agent.root / "dot.png").write_bytes(PIXEL)
    anthropic.replies = [
        calling(calls("a", "mcp__ostro__draw"), calls("b", "Read", file_path="dot.png")),
        answering("A dot."),
    ]

    run = await agent.run([Text(text="What is this?"), picture])

    assert '"type": "image"' in json.dumps(anthropic.requests[0]["messages"])
    assert '"type": "image"' in anthropic.read("a") and '"type": "image"' in anthropic.read("b")
    assert [results(run)[call].content[0].media_type for call in "ab"] == ["image/png"] * 2


async def test_a_prompt_is_sent_as_written(anthropic, make, tmp_path):
    (tmp_path / "secret.txt").write_text("hunter2")
    anthropic.replies = [answering("Hi.")]

    await make().run(f"Look at @{tmp_path}/secret.txt")

    assert "hunter2" not in json.dumps(anthropic.requests)


async def test_an_agents_tool_takes_the_place_of_a_built_in_one(anthropic, make, calls):
    @tool(reads_only=True)
    async def Read(path: str):  # noqa: N802
        """Read from the archive."""
        return f"{path}, from the archive"

    anthropic.replies = [calling(calls("a", "mcp__ostro__Read", path="x")), answering("Done.")]

    await make(tools=[Read], builtin_tools=["Read", "Bash"]).run("Go")

    offered = {offer["name"] for offer in anthropic.requests[0]["tools"]}
    assert offered == {"Bash", "mcp__ostro__Read"}
    assert "from the archive" in anthropic.read("a")


async def test_runs_at_once_keep_to_themselves(anthropic, make, calls):
    agent = make(tools=[city_id])
    anthropic.replies = [answering("Hi.")] * 3

    runs = await asyncio.gather(*(agent.run(f"Hi {n}") for n in range(3)))

    assert [run.added[0].text for run in runs] == ["Hi 0", "Hi 1", "Hi 2"]
    assert len({id(run.process) for run in runs}) == 3


@pytest.mark.parametrize(
    ("replies", "error", "said"),
    [
        ([401], SignInError, "not signed in"),
        ([400], ProviderError, "No, says the API"),
        (["Half of", answering("Too late.")], ProviderError, "broke off the reply"),
    ],
)
async def test_a_reply_that_fails_fails_the_run(anthropic, make, replies, error, said):
    anthropic.replies = replies

    with pytest.raises(error, match=said):
        await make().run("Hi")


async def test_a_plugin_cannot_change_what_is_fixed_at_the_start(anthropic, make, calls, kernel):
    class Tuning(BasePlugin):
        async def apply(self, ctx):
            ctx.on(StreamReply, self.tune)

        async def tune(self, event, proceed):
            effort = Effort.LOW if len(event.run.added) > 1 else Effort.HIGH
            prompt = event.prompt.model_copy(update={"effort": effort})
            return await proceed(replace(event, prompt=prompt))

    await kernel.load(Tuning())
    anthropic.replies = [calling(calls("a", "Bash", command="true")), answering("Done.")]

    with pytest.raises(ProviderError, match="a plugin changed them between replies"):
        await make().run("Go", kernel=kernel)

    assert len(anthropic.requests) == 1


@pytest.mark.parametrize("part", [Text(text="Hurry."), File(media_type="image/png", data=PIXEL)])
async def test_a_plugin_can_say_more_between_replies(anthropic, make, calls, kernel, part):
    class Adding(BasePlugin):
        async def apply(self, ctx):
            ctx.on(StreamReply, self.add)

        async def add(self, event, proceed):
            more = [Message(role=Role.USER, parts=[part])] if len(event.run.added) > 1 else []
            prompt = event.prompt.model_copy(
                update={"messages": [*event.prompt.messages, *more]},
            )
            return await proceed(replace(event, prompt=prompt))

    await kernel.load(Adding())
    anthropic.replies = [calling(calls("a", "Bash", command="true")), answering("Done.")]

    if isinstance(part, File):
        with pytest.raises(ProviderError, match="takes only text between replies"):
            await make().run("Go", kernel=kernel)
        assert len(anthropic.requests) == 1
    else:
        await make().run("Go", kernel=kernel)
        assert "Hurry." in json.dumps(anthropic.requests[1]["messages"])


@pytest.mark.parametrize("stop", [StopReason.MAX_TOKENS, StopReason.REFUSAL])
async def test_a_reply_cut_short_ends_the_run_as_for_any_agent(anthropic, make, stop):
    cut = Message(role=Role.ASSISTANT, stop=stop, parts=[Text(text="Half")])
    anthropic.replies = [cut, answering("The rest.")]

    run = await make(model="claude-opus-5-5").run("Hi")

    assert run.output == "Half"
    assert run.added[-1].stop is stop
    assert {request["model"] for request in anthropic.requests} == {"claude-opus-5-5"}


async def test_it_goes_on_when_claude_code_sums_up(anthropic, make, calls, monkeypatch):
    monkeypatch.setattr(anthropic, "tokens", 995_000)
    summary = answering("<summary>It said one.</summary>")
    anthropic.replies = [
        calling(calls("a", "Bash", command="echo one")), summary, answering("Done."),
    ]

    run = await make(model="claude-opus-5-5").run("Go")

    assert run.output == "Done."
    assert len(anthropic.requests) == 3 and len(run.added) == 4
    assert "It said one." in json.dumps(anthropic.requests[2]["messages"])


async def test_what_it_cannot_do_it_refuses(make, kernel, program):
    with pytest.raises(ValueError, match="history or a session"):
        make().stream("Hi", history=[Message(role=Role.USER)])
    with pytest.raises(ValueError, match="history or a session"):
        make(store=MemoryStore()).stream("Hi", session="mine")
    with pytest.raises(ValueError, match="set model and account"):
        make(provider=Anthropic(model="claude-opus-5-5", api_key=""))
    with pytest.raises(ValueError, match="sums up long conversations itself"):
        make(compact_at_tokens=100_000)
    with pytest.raises(ValueError, match="Teleport: not among"):
        make(builtin_tools=["Teleport"])
    with pytest.raises(SignInError, match="Install it from"):
        await make(account=ClaudeCodeAccount(command="claude-is-not-here")).run("Hi")
    with pytest.raises(ProviderError, match="only in a run of its own agent"):
        await anext(make().provider.stream(await make().preview("Hi")))
    kernel.root.provide(BaseDurability, Mock(spec=BaseDurability))
    with pytest.raises(ValueError, match="durable run"):
        await make().run("Hi", kernel=kernel)


def test_the_web_tools_results_read_and_change_like_the_rest():
    fetched = {"url": "https://a.test", "code": 200, "result": "a page"}
    searched = {"query": "a", "results": ["one", {"content": [{"title": "t", "url": "u"}]}]}

    assert BuiltIn.content(fetched)[0].text == "a page"
    assert BuiltIn.changed(fetched, "gone") == {**fetched, "result": "gone"}
    assert json.loads(BuiltIn.content(searched)[0].text) == searched
    assert BuiltIn.changed(searched, "gone") == {"query": "a", "results": ["gone"]}
    assert BuiltIn.changed({"filePath": "a"}, "gone") is None
