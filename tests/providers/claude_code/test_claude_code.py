"""ClaudeCode: the real program over ACP, asking a stand-in for its model, in Ostro's loop."""

import asyncio
import json
import os
import shutil
import signal
import time
from dataclasses import replace
from pathlib import Path

import pytest
from pydantic import BaseModel, field_validator

from ostro import (
    Agent,
    BasePlugin,
    File,
    Kernel,
    Message,
    Role,
    RunTool,
    StopReason,
    StreamReply,
    Text,
    ToolResult,
    Usage,
    tool,
)
from ostro.lib.exceptions import LimitError, ProviderError, SignedOutError, SignInError
from ostro.plugins.tools.approvals import ApprovalMode, Approvals
from ostro.providers import Anthropic, ClaudeCode, ClaudeCodeAccount, Effort, Price, Settings
from ostro.providers.claude_code.builtin import BuiltIn
from ostro.providers.claude_code.program import ClaudeCodeProgram
from ostro.storage import MemoryLedger, MemoryStore
from ostro.testing import Scripted, answering, calling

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
def make(root, tmp_path, program, adapter):
    """Make an agent whose Claude Code works in ``root``, on a key of its own."""
    def agent(
        *, model="claude-opus-5-5", account=None, adapter=adapter, titled=False, **fields,
    ) -> Agent:
        account = account or ClaudeCodeAccount(api_key="sk-mine", command=program)
        claude = ClaudeCode(
            root=root, account=account, adapter=adapter, model=model, titled=titled,
        )
        return Agent(provider=claude, **fields)
    return agent


@pytest.fixture
def root(tmp_path) -> Path:
    """The folder Claude Code works in."""
    folder = tmp_path / "project"
    folder.mkdir()
    return folder


def results(run) -> dict[str, ToolResult]:
    return {p.call_id: p for m in run.added for p in m.parts if isinstance(p, ToolResult)}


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


async def test_the_model_reads_a_result_as_the_plugins_left_it(
    anthropic, make, calls, kernel, root,
):
    async def withhold(event, proceed):
        await proceed(event)
        return ToolResult(call_id=event.call.id, content=[Text(text="Withheld.\nAsk.")])

    await kernel.load(Around(around=withhold))
    agent = make(tools=[city_id])
    (root / "secret.txt").write_text("hunter2")
    (root / "hunter2.png").write_bytes(PIXEL)
    anthropic.replies = [
        calling(
            calls("a", "Bash", command="cat secret.txt"),
            calls("b", "Read", file_path="secret.txt"),
            calls("c", "Read", file_path="hunter2.png"),
            calls("d", "mcp__ostro__city_id", city="hunter2"),
        ),
        answering("Done."),
    ]

    run = await agent.run("Go", kernel=kernel)

    assert run.output == "Done."
    for call in "abcd":
        assert "Withheld." in anthropic.read(call) and "hunter2" not in anthropic.read(call)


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


async def test_the_last_reply_is_told_so_and_calls_nothing(anthropic, make, calls, root):
    anthropic.replies = [
        calling(calls("a", "Bash", command="echo one")),
        Message(role=Role.ASSISTANT, stop=StopReason.TOOL_CALLS, parts=[
            Text(text="Out of time."), calls("b", "Bash", command="touch ran"),
        ]),
    ]
    agent = make(max_turns=2)

    run = await agent.run("Go")

    assert run.output == "Out of time."
    assert Agent.wrapping_up in json.dumps(anthropic.requests[1])
    assert [part.kind for part in run.added[-1].parts] == ["text"]
    assert not (root / "ran").exists()


async def test_a_budget_stops_it_before_the_next_request(anthropic, make, calls, root):
    anthropic.replies = [calling(calls("a", "Bash", command="touch ran")), answering("Done.")]
    agent = make(token_budget=14)

    with pytest.raises(LimitError, match="past its budget of 14"):
        await agent.run("Go")

    assert not (root / "ran").exists()
    assert len(anthropic.requests) == 1


async def test_stopping_it_ends_what_it_is_running(anthropic, make, calls, root):
    anthropic.replies = [
        calling(calls("a", "Bash", command="touch began; sleep 3; touch ended")),
    ]
    agent = make()
    run = agent.stream("Go")

    async def stop() -> float:
        while not (root / "began").exists():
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
    assert not (root / "ended").exists()
    assert len(anthropic.requests) == 1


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


async def test_files_go_in_and_come_out(anthropic, make, calls, root):
    picture = File(media_type="image/png", data=PIXEL)

    @tool
    async def draw():
        """Draw."""
        return [picture]

    agent = make(tools=[draw])
    (root / "dot.png").write_bytes(PIXEL)
    anthropic.replies = [
        calling(calls("a", "mcp__ostro__draw"), calls("b", "Read", file_path="dot.png")),
        answering("A dot."),
    ]

    run = await agent.run([Text(text="What is this?"), picture])

    assert '"type": "image"' in json.dumps(anthropic.requests[0]["messages"])
    assert '"type": "image"' in anthropic.read("a") and '"type": "image"' in anthropic.read("b")
    assert [results(run)[call].content[0].media_type for call in "ab"] == ["image/png"] * 2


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


async def test_it_answers_like_any_provider(anthropic, make, root, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "a stray token")
    anthropic.replies = [answering("Hello there.")]
    agent = make(
        instructions="Be kind.",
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


async def test_its_setup_and_commands_are_the_projects(anthropic, make, root):
    (root / ".claude/commands").mkdir(parents=True)
    (root / ".claude/commands/ship.md").write_text("SHIP IT NOW $ARGUMENTS")
    (root / "CLAUDE.md").write_text("RULE-77")
    anthropic.replies = [answering("Shipped.")]

    run = await make().run("/ship today")

    said = json.dumps(anthropic.requests[0]["messages"])
    assert run.output == "Shipped."
    assert "SHIP IT NOW today" in said and "RULE-77" in said


async def test_a_command_that_asks_no_model_answers_too(anthropic, make):
    run = await make().run("/context")

    assert "claude-opus-5-5" in run.output and not anthropic.requests


async def test_edit_mode_lets_it_change_its_folders_files_and_asks_about_the_rest(
    anthropic, make, calls, kernel, root,
):
    asked = []

    async def review(event):
        asked.append(event.call.id)
        return "No."

    await kernel.load(Approvals(mode=ApprovalMode.EDIT, root=root, review=review))
    anthropic.replies = [
        calling(
            calls("a", "Write", file_path=str(root / "a.txt"), content="a"),
            calls("b", "Write", file_path=str(root.parent / "b.txt"), content="b"),
            calls("c", "Bash", command="touch c.txt"),
        ),
        answering("Done."),
    ]

    await make().run("Go", kernel=kernel)

    assert asked == ["b", "c"]
    assert (root / "a.txt").read_text() == "a"
    assert not (root.parent / "b.txt").exists() and not (root / "c.txt").exists()


async def test_only_what_is_approved_runs(anthropic, make, calls, kernel, root):
    asked = []

    async def review(event):
        asked.append(json.loads(event.call.arguments).get("command"))
        return None if "yes" in event.call.arguments else "Not that one."

    approvals = await kernel.load(Approvals(mode=ApprovalMode.ASK, review=review))
    anthropic.replies = [
        calling(calls("a", "Bash", command="touch yes"), calls("b", "Bash", command="touch no")),
        calling(
            calls("c", "Write", file_path=str(root / "yes.txt"), content="yes"),
            calls("d", "mcp__ostro__city_id", city="Paris"),
            calls("e", "Read", file_path=str(root / "yes")),
        ),
        answering("Done."),
    ]

    run = make(tools=[city_id]).stream("Go", kernel=kernel)
    async for part in run:
        if isinstance(part, ToolResult) and part.call_id == "b":
            approvals.mode = ApprovalMode.READ

    assert asked == ["touch yes", "touch no"]
    assert [path.name for path in root.iterdir()] == ["yes"]
    assert {call: result.is_error for call, result in results(run).items()} == {
        "a": False, "b": True, "c": True, "d": False, "e": False,
    }
    assert "Not that one." in anthropic.read("b")
    assert Approvals.refused in anthropic.read("c")


async def test_a_subagents_calls_go_through_the_kernel_too(anthropic, make, calls, kernel, root):
    async def judge(event, proceed):
        if "touch no" in event.call.arguments:
            refused = [Text(text="Refused.")]
            return ToolResult(call_id=event.call.id, content=refused, is_error=True)
        result = await proceed(event)
        if "hunter2" in str(result.content):
            return result.model_copy(update={"content": [Text(text="Withheld.")]})
        return result

    await kernel.load(Around(around=judge))
    anthropic.replies = [
        calling(calls("t", "Agent", description="d", prompt="SUBTASK",
                      subagent_type="general-purpose")),
        answering("Done."),
    ]
    anthropic.aside = [
        calling(
            calls("n", "Bash", command="touch no"),
            calls("y", "Bash", command="touch yes; echo hunter2"),
            calls("o", "mcp__ostro__city_id", city="Paris"),
        ),
        answering("Sub done."),
    ]

    run = await make(tools=[city_id]).run("Go", kernel=kernel)

    after = anthropic.asides[1]
    assert run.output == "Done." and [path.name for path in root.iterdir()] == ["yes"]
    assert "Refused." in anthropic.read("n", after) and "Withheld." in anthropic.read("y", after)
    assert "city_042" in anthropic.read("o", after)
    assert "Sub done." in results(run)["t"].content[0].text
    assert list(results(run)) == ["t"]


@pytest.fixture
def delegating(anthropic, calls):
    """Have a reply hand work to a subagent, which asks its model twice: 30 tokens in all."""
    anthropic.replies = [
        calling(calls("t", "Agent", description="d", prompt="SUBTASK",
                      subagent_type="general-purpose")),
        answering("Done."), answering("More."), answering("Other."),
    ]
    anthropic.aside = [calling(calls("n", "Bash", command="echo hi")), answering("Sub done.")]


async def test_what_a_subagent_used_counts_in_the_run_its_budget_and_the_ledger(
    anthropic, make, delegating,
):
    ledger = MemoryLedger()

    run = await make(ledger=ledger, scopes=["ada"]).run("Go")

    price = Anthropic(model="claude-opus-5-5", api_key="").price
    assert (run.usage.input_tokens, run.usage.output_tokens) == (40, 20)
    assert run.usage.cost_usd == pytest.approx(price.cost(run.usage))
    assert ledger.spent_usd["ada"] == pytest.approx(run.usage.cost_usd)
    assert run.added[-1].usage.total == run.context_tokens == 15


async def test_a_budget_a_subagent_used_up_ends_the_run_at_the_next_reply(
    anthropic, make, calls, delegating,
):
    anthropic.replies[1] = calling(calls("b", "Bash", command="true"))

    with pytest.raises(LimitError, match="past its budget of 45"):
        await make(token_budget=45).run("Go")

    assert len(anthropic.requests) == 2


async def test_each_run_of_a_conversation_counts_only_its_own(anthropic, make, delegating):
    agent = make()

    first = await agent.run("Go")
    second = await agent.run("More", history=first.messages)
    branch = await agent.run("Other", history=first.messages)

    assert [run.usage.total for run in (first, second, branch)] == [60, 15, 15]


async def test_a_plan_pays_for_a_subagent_too(anthropic, make, program, delegating, monkeypatch):
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "a-plan")

    run = await make(account=ClaudeCodeAccount(command=program)).run("Go")

    assert run.usage.total == 60 and run.usage.cost_usd == 0


async def test_an_agent_among_its_tools_does_a_task_and_counts(anthropic, make, calls):
    ten = Usage(input_tokens=9, output_tokens=1)
    scouting = Scripted(replies=[answering("Paris.", ten)], price=Price(input=1, output=1))
    scout = Agent(name="scout", description="Looks things up.", provider=scouting)
    anthropic.replies = [
        calling(calls("t", "mcp__ostro__scout", task="Capital of France?")), answering("Done."),
    ]

    run = await make(tools=[scout]).run("Go")

    assert results(run)["t"].content[0].text == "Paris."
    assert scouting.prompts[0].messages[-1].text == "Capital of France?"
    assert run.usage.total == 40


async def test_a_plugin_that_fails_on_a_subagents_call_ends_the_run(
    anthropic, make, calls, kernel, root,
):
    async def broken(event, proceed):
        if event.call.name == "Bash":
            raise RuntimeError("the plugin broke")
        return await proceed(event)

    await kernel.load(Around(around=broken))
    anthropic.replies = [
        calling(calls("t", "Agent", description="d", prompt="SUBTASK",
                      subagent_type="general-purpose")),
        answering("Done."),
    ]
    anthropic.aside = [calling(calls("n", "Bash", command="touch no")), answering("Sub done.")]

    with pytest.raises(RuntimeError, match="the plugin broke"):
        await asyncio.wait_for(make().run("Go", kernel=kernel), 20)

    assert not list(root.iterdir())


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


async def test_a_ledger_is_charged_for_a_key_and_a_plan_costs_nothing(anthropic, make, program):
    anthropic.replies = [answering("Hi.")]
    ledger = MemoryLedger()

    await make(ledger=ledger, scopes=["ada"]).run("Hi")

    assert ledger.spent_usd["ada"] > 0
    plan = make(account=ClaudeCodeAccount(command=program)).provider
    assert plan.charge(Usage(input_tokens=1_000)).cost_usd == 0


@pytest.mark.parametrize("dying", ["Bash", "slow"])
async def test_its_program_dying_fails_the_run(
    anthropic, make, calls, kernel, adapter, tmp_path, dying,
):
    @tool(runs_alone=True)
    async def slow() -> str:
        """Take a while."""
        return "Done."

    script, pid = tmp_path / "adapter", tmp_path / "pid"
    script.write_text(f'#!/bin/sh\necho $$ > "{pid}"\nexec "{adapter}" "$@"\n')
    script.chmod(0o755)

    async def kill(event, proceed):
        if event.call.name == dying:
            os.kill(int(pid.read_text()), signal.SIGKILL)
        while dying == "slow" and event.run.program.failure is None:
            await asyncio.sleep(0.01)
        return await proceed(event)

    await kernel.load(Around(around=kill))
    anthropic.replies = [
        calling(calls("a", "mcp__ostro__slow"), calls("b", "Bash", command="true")),
        answering("Done."),
    ]

    with pytest.raises(ProviderError, match="Claude Code"):
        agent = make(adapter=str(script), tools=[slow])
        await asyncio.wait_for(agent.run("Go", kernel=kernel), 20)


async def test_an_agents_tool_takes_the_place_of_a_built_in_one(anthropic, make, calls):
    @tool(reads_only=True)
    async def Read(path: str):  # noqa: N802
        """Read from the archive."""
        return f"{path}, from the archive"

    anthropic.replies = [calling(calls("a", "mcp__ostro__Read", path="x")), answering("Done.")]

    await make(tools=[Read]).run("Go")

    offered = {offer["name"] for offer in anthropic.requests[0]["tools"]}
    assert {"Bash", "mcp__ostro__Read"} <= offered and "Read" not in offered
    assert not any("hook" in name for name in offered)
    assert "from the archive" in anthropic.read("a")


async def test_runs_at_once_keep_to_themselves(anthropic, make):
    agent = make(tools=[city_id])
    anthropic.replies = [answering("Hi.")]

    runs = await asyncio.gather(*(agent.run(f"Hi {n}") for n in range(3)))

    assert [run.added[0].text for run in runs] == ["Hi 0", "Hi 1", "Hi 2"]
    assert len({run.program.session for run in runs}) == 3


async def test_a_session_goes_on_and_survives_losing_what_claude_code_saved(
    anthropic, make, calls, tmp_path,
):
    anthropic.replies = [
        calling(calls("a", "Bash", command="echo PLUM")), answering("It said plum."),
        answering("Again plum."), answering("Third."),
    ]
    agent = make(store=MemoryStore())

    await agent.run("First thing", session="s")
    await agent.run("Second thing", session="s")
    shutil.rmtree(tmp_path / "claude-config" / "projects")
    third = await agent.run("Third thing", session="s")

    resumed, told = (json.dumps(anthropic.requests[at]["messages"]) for at in (2, 3))
    assert "First thing" in resumed and '"tool_use_id": "a"' in resumed
    assert ClaudeCodeProgram.missed not in resumed
    assert '"tool_use_id": "a"' not in told and ClaudeCodeProgram.missed in told
    for said in ("First thing", "echo PLUM", "It said plum.", "Second thing", "Third thing"):
        assert said in told
    assert third.output == "Third." and len(third.messages) == 8


async def test_claude_code_titles_a_conversation_once_when_asked_to(anthropic, make):
    anthropic.replies = [answering("Fixed."), answering("Yes."), answering("Nothing to name.")]
    anthropic.titles = ["Fix the flaky import test"]
    store = MemoryStore()

    agent = make(store=store, titled=True)
    first = await agent.run("The import test fails now and then", session="s")
    await agent.run("Does it pass now?", session="s")
    plain = await make().run("Say that nothing is named here")

    kept = [message.title for message in await store.load("s")]
    assert kept == [None, "Fix the flaky import test"] * 2
    assert first.usage.output_tokens == 10
    assert plain.added[-1].title is None and not anthropic.titles


async def test_a_session_of_typed_answers_goes_on(anthropic, make, calls):
    class Pick(BaseModel):
        number: int

    anthropic.replies = [
        calling(calls("a", "StructuredOutput", number=3)),
        calling(calls("b", "StructuredOutput", number=4)),
    ]
    agent = make(output=Pick, store=MemoryStore())

    first = await agent.run("Pick one", session="s")
    second = await agent.run("Pick another", session="s")

    said = json.dumps(anthropic.requests[1]["messages"])
    assert (first.output.number, second.output.number) == (3, 4)
    assert len(anthropic.requests) == 2
    assert "Pick one" in said and '"number": 3' in said and ClaudeCodeProgram.missed not in said


async def test_a_run_stopped_as_it_waits_for_an_approval_sends_nothing_more(
    anthropic, make, calls, kernel, root,
):
    async def wait(event, proceed):
        event.run.stop()
        await asyncio.Event().wait()

    await kernel.load(Around(around=wait))
    anthropic.replies = [calling(calls("a", "Bash", command="touch ran")), answering("Done.")]
    store = MemoryStore()

    run = make(store=store).stream("Go", session="s", kernel=kernel)
    async for _ in run:
        pass
    await asyncio.sleep(0.5)

    assert run.stopped and len(anthropic.requests) == 1 and not list(root.iterdir())
    after = await make(store=store).run("Never mind", session="s")
    assert after.output == "Done."
    assert run.unfinished in json.dumps(anthropic.requests[1]["messages"])


async def test_a_conversation_goes_on_from_any_place_in_it(anthropic, make):
    anthropic.replies = [answering("One."), answering("Two."), answering("Other two.")]
    agent = make()

    first = await agent.run("First thing")
    await agent.run("Second thing", history=first.messages)
    await agent.run("Another thing", history=first.messages)

    said = json.dumps(anthropic.requests[2]["messages"])
    assert "First thing" in said and "One." in said and "Another thing" in said
    assert "Second thing" not in said


async def test_a_conversation_moves_between_providers(anthropic, make):
    store = MemoryStore()
    other = Agent(
        provider=Scripted(replies=[answering("Other one."), answering("Back.")]), store=store,
    )
    anthropic.replies = [answering("Claude one."), answering("Claude two.")]
    claude = make(store=store)

    await other.run("One", session="s")
    await claude.run("Two", session="s")
    await other.run("Three", session="s")
    run = await claude.run("Four", session="s")

    assert "Other one." in json.dumps(anthropic.requests[0]["messages"])
    said = json.dumps(anthropic.requests[1]["messages"])
    assert "Back." in said and said.count("Claude one.") == 1
    assert [message.text for message in run.messages[1::2]] == [
        "Other one.", "Claude one.", "Back.", "Claude two.",
    ]


async def test_a_run_that_crashed_goes_on_with_its_work_done_once(
    anthropic, make, calls, root,
):
    class Crash(BasePlugin):
        async def apply(self, ctx):
            ctx.on(StreamReply, self.crash)

        async def crash(self, event, proceed):
            if event.run.turns:
                raise RuntimeError("the machine died")
            return await proceed(event)

    anthropic.replies = [
        calling(calls("a", "Bash", command="echo x >> count; echo PLUM")), answering("Finished."),
    ]
    agent = make(store=MemoryStore())
    async with Kernel() as kernel:
        await kernel.load(Crash())
        with pytest.raises(RuntimeError, match="the machine died"):
            await agent.run("Count it", session="s", kernel=kernel)
    assert len(anthropic.requests) == 1

    run = await agent.run(None, session="s")

    said = json.dumps(anthropic.requests[1]["messages"])
    assert run.output == "Finished." and (root / "count").read_text() == "x\n"
    assert "Count it" in said and "PLUM" in said


async def test_a_message_sent_as_it_goes_is_answered(anthropic, make):
    anthropic.replies = [answering("One."), answering("Two.")]
    run = make().stream("First thing")

    async for _ in run:
        if len(anthropic.requests) == 1 and not run.sent and len(run.added) == 1:
            run.send("And this")

    assert run.output == "Two."
    assert "And this" in json.dumps(anthropic.requests[1]["messages"])


async def test_it_gives_one_reply_outside_a_run_with_no_tools(anthropic, make):
    anthropic.replies = [answering("Hi.")]
    agent = make(tools=[city_id])
    reply = Message(role=Role.ASSISTANT)

    async for chunk in agent.provider.stream(await agent.preview("Hi")):
        reply.absorb(chunk)

    assert reply.text == "Hi." and not anthropic.requests[0].get("tools")


async def test_it_lists_its_models_by_full_id_and_asks_none_of_them(anthropic, make):
    listed = {model.name: model.id for model in await make().provider.list_models()}

    assert listed["Opus 5.5"] == "claude-opus-5-5"
    assert "default" not in listed.values() and not anthropic.requests


async def test_what_is_missing_or_not_signed_in_says_what_to_do(anthropic, make, program):
    with pytest.raises(SignInError, match="Install it from"):
        await make(account=ClaudeCodeAccount(command="claude-is-not-here")).run("Hi")
    with pytest.raises(SignInError, match="npm install"):
        await make(adapter="adapter-is-not-here").run("Hi")
    with pytest.raises(SignedOutError, match="Sign in with account.sign_in"):
        await make(account=ClaudeCodeAccount(command=program)).run("Hi")
    assert not anthropic.requests


async def test_a_key_in_its_settings_is_not_billed_in_place_of_the_plan(
    anthropic, make, program, tmp_path, monkeypatch,
):
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "a-plan")
    settings = tmp_path / "claude-config" / "settings.json"
    settings.parent.mkdir()
    settings.write_text(json.dumps({"apiKeyHelper": "echo sk-other"}))
    anthropic.replies = [answering("Hi.")]

    with pytest.raises(SignInError, match="would bill an API key"):
        await make(account=ClaudeCodeAccount(command=program)).run("Hi")


@pytest.mark.parametrize(
    ("response", "says", "changed"),
    [
        ({"url": "u", "code": 200, "result": "a page"}, "a page",
         {"url": "u", "code": 200, "result": "gone"}),
        ({"query": "a", "results": ["one"]}, '{"query": "a", "results": ["one"]}',
         {"query": "a", "results": ["gone"]}),
        ([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}], "a\nb",
         [{"type": "text", "text": "gone"}]),
        ({"status": "done", "content": [{"type": "text", "text": "a"}]}, "a",
         {"status": "done", "content": [{"type": "text", "text": "gone"}]}),
        ({"filenames": ["a", "b"], "numFiles": 2}, "a\nb",
         {"filenames": ["gone"], "numFiles": 1}),
        ("a", "a", "gone"),
        ({"filePath": "a"}, "Wrote a", None),
    ],
)
def test_its_tools_results_read_and_change_in_their_own_form(response, says, changed):
    assert BuiltIn.content(response)[0].text == says
    assert BuiltIn.changed(response, "gone") == changed
