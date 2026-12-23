"""Claude Code in a durable run: the real program, on workers that are killed under it."""

import asyncio
import json
import os
import signal
import subprocess
import sys
import uuid
from pathlib import Path

import pytest
from temporalio.client import WorkflowFailureError
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Replayer

from ostro.plugins.durability.temporal import OstroPlugin
from ostro.testing import answering, calling
from tests.plugins.durability.coding import CodingFlow, Task, on_worker
from tests.plugins.durability.test_git import git, remote  # noqa: F401
from tests.providers.claude_code.conftest import (  # noqa: F401
    adapter,
    anthropic,
    calls,
    program,
)

LOST = "This call was cut off"


class Machine:
    """A worker's process, and all it started."""

    def __init__(self, process: asyncio.subprocess.Process) -> None:
        self.process = process

    def running(self) -> list[int]:
        """Return the ids of its processes, its own first."""
        listed = subprocess.run(["ps", "-axo", "pid=,ppid="], capture_output=True, check=True)
        parents = [tuple(map(int, line.split())) for line in listed.stdout.splitlines()]
        found = [self.process.pid]
        for one in found:
            found.extend(child for child, parent in parents if parent == one)
        return found

    async def die(self) -> None:
        """Kill it all at once, as a machine that loses its power does."""
        for one in self.running():
            try:
                os.kill(one, signal.SIGKILL)
            except ProcessLookupError:
                pass
        await self.process.wait()


class World:
    """A Temporal server, the machines that work for it, and the workflow under test."""

    def __init__(self, client, folder) -> None:
        self.client, self.folder, self.queue = client, folder, f"q-{uuid.uuid4()}"
        self.root = folder / "project"
        self.root.mkdir()
        self.machines: list[Machine] = []
        self.flow = None

    async def machine(self, home: str | None = None, root: Path | None = None) -> Machine:
        """Start a machine. It has none of another's Claude Code files unless it shares ``home``.

        Its project is in ``root``, or in the folder every machine shares.
        """
        config = self.folder / (home or f"home-{len(self.machines)}")
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "tests.plugins.durability.coding",
            self.client.service_client.config.target_host, self.queue,
            env={**os.environ, "CLAUDE_CONFIG_DIR": str(config), "ROOT": str(root or self.root)},
            stdout=subprocess.PIPE,
        )
        self.machines.append(Machine(process))
        assert await asyncio.wait_for(process.stdout.readline(), 20) == b"ready\n"
        return self.machines[-1]

    async def start(self, prompt: str = "Go", **task) -> None:
        self.flow = await self.client.start_workflow(
            CodingFlow.run, Task(prompt, **task), id=self.queue, task_queue=self.queue,
        )

    async def until(self, ready) -> None:
        async with asyncio.timeout(25):
            while not await ready():
                await asyncio.sleep(0.05)

    async def there(self, name: str) -> None:
        """Wait for a file in the project."""
        async def ready():
            return (self.root / name).exists()
        await self.until(ready)

    async def decide(self, call_id: str, refusal: str | None = None) -> None:
        """Decide on a call, which may not have been made yet."""
        await self.flow.signal(CodingFlow.decide, args=[call_id, refusal])

    async def asked(self, call_id: str) -> None:
        async def ready():
            return call_id in await self.flow.query(CodingFlow.reviewing)
        await self.until(ready)

    async def result(self) -> dict:
        """Return what the run came to, having checked that its history replays."""
        done = await asyncio.wait_for(self.flow.result(), 30)
        replayer = Replayer(workflows=[CodingFlow], plugins=[OstroPlugin(agent=on_worker)])
        await replayer.replay_workflow(await self.flow.fetch_history())
        return done


@pytest.fixture
async def world(anthropic, program, adapter, tmp_path, monkeypatch):  # noqa: F811
    named = {
        "ROOT": tmp_path / "project", "SESSIONS": tmp_path / "sessions", "PROGRAM": program,
        "ADAPTER": adapter,
    }
    for name, value in named.items():
        monkeypatch.setenv(name, str(value))
    plugin = OstroPlugin(agent=on_worker)
    async with await WorkflowEnvironment.start_time_skipping(plugins=[plugin]) as env:
        world = World(env.client, tmp_path)
        yield world
        for machine in world.machines:
            if machine.process.returncode is None:
                await machine.die()


async def test_the_workflows_plugins_decide_on_every_call(world, anthropic, calls):  # noqa: F811
    anthropic.replies = [
        calling(
            calls("a", "Bash", command="touch no"),
            calls("b", "Bash", command="touch yes; echo hunter2"),
            calls("c", "mcp__ostro__look_up", order="A7"),
        ),
        answering("Done."),
    ]
    await world.machine()
    await world.start(review=True, withhold="hunter2")
    await world.decide("a", "Not that one.")
    await world.decide("b")
    await world.decide("c")

    done = await world.result()

    assert done["output"] == "Done." and done["tokens"] == 30
    assert [path.name for path in world.root.iterdir()] == ["yes"]
    assert "Not that one." in anthropic.read("a") and "Withheld." in anthropic.read("b")
    assert "A7 shipped" in anthropic.read("c")


async def test_a_subagents_calls_are_decided_in_the_workflow(world, anthropic, calls):  # noqa: F811
    anthropic.replies = [
        calling(calls("t", "Agent", description="d", prompt="SUBTASK",
                      subagent_type="general-purpose")),
        answering("Done."),
    ]
    anthropic.aside = [
        calling(
            calls("n", "Bash", command="touch no"), calls("y", "Bash", command="touch yes"),
            calls("o", "mcp__ostro__look_up", order="A7"),
        ),
        answering("Sub done."),
    ]
    await world.machine()
    await world.start(review=True)
    await world.decide("n", "Refused.")
    await world.decide("y")
    await world.decide("o")

    done = await world.result()

    assert done["output"] == "Done." and list(done["results"]) == ["t"]
    assert [path.name for path in world.root.iterdir()] == ["yes"]
    assert "Refused." in anthropic.read("n", anthropic.asides[1])
    assert "A7 shipped" in anthropic.read("o", anthropic.asides[1])


async def test_a_plugin_that_fails_on_a_subagents_call_fails_the_run(
    world, anthropic, calls,  # noqa: F811
):
    anthropic.replies = [
        calling(calls("t", "Agent", description="d", prompt="SUBTASK",
                      subagent_type="general-purpose")),
    ]
    anthropic.aside = [calling(calls("n", "Bash", command="touch no"))]
    await world.machine()
    await world.start(breaks_on="touch no")

    with pytest.raises(WorkflowFailureError) as failed:
        await world.result()

    assert "the plugin broke" in str(failed.value.cause)
    assert not list(world.root.iterdir()) and len(anthropic.asides) == 1


@pytest.mark.parametrize("session", ["s", None])
async def test_a_machine_dies_as_a_person_decides(world, anthropic, calls, session):  # noqa: F811
    anthropic.replies = [
        calling(calls("a", "Bash", command="echo x >> count")),
        calling(calls("b", "Bash", command="echo y >> count")),
        calling(calls("c", "Bash", command="echo y >> count")),
        answering("Done."),
    ]
    first = await world.machine()
    await world.start(review=True, session=session)
    await world.decide("a")
    await world.asked("b")
    await first.die()
    await world.machine()
    await world.decide("b")
    await world.decide("c")

    done = await world.result()

    assert done["output"] == "Done." and (world.root / "count").read_text() == "x\ny\n"
    assert done["results"]["b"][0] and LOST in done["results"]["b"][1]
    told = json.dumps(anthropic.requests[2]["messages"])
    assert "Go" in told and "echo x >> count" in told and LOST in told


async def test_a_machine_dies_as_a_command_runs_and_it_is_not_run_again(
    world, anthropic, calls,  # noqa: F811
):
    anthropic.replies = [
        calling(calls("a", "Bash", command="echo x >> count; sleep 30")), answering("Checked."),
    ]
    first = await world.machine()
    await world.start()
    await world.there("count")
    await first.die()
    await world.machine()

    done = await world.result()

    assert done["output"] == "Checked." and (world.root / "count").read_text() == "x\n"
    assert done["results"]["a"][0] and LOST in json.dumps(anthropic.requests[1]["messages"])


async def test_a_machine_dies_as_the_model_replies(world, anthropic, calls):  # noqa: F811
    anthropic.replies = [
        calling(calls("a", "Bash", command="echo x >> count")), answering("Lost."),
        answering("Done."),
    ]
    replying, send = asyncio.Event(), anthropic.stream

    def stream(reply):
        if len(anthropic.requests) == 2:
            replying.set()
            return b": nothing yet\n\n"
        return send(reply)

    anthropic.stream = stream
    first = await world.machine()
    await world.start()
    await asyncio.wait_for(replying.wait(), 20)
    await first.die()
    await world.machine()

    done = await world.result()

    assert done["output"] == "Done." and (world.root / "count").read_text() == "x\n"
    assert "echo x >> count" in json.dumps(anthropic.requests[-1]["messages"])


async def test_a_session_claude_code_was_killed_in_is_told_to_the_next_one(
    world, anthropic, calls,  # noqa: F811
):
    anthropic.replies = [
        calling(calls("a", "Bash", command="echo PLUM")),
        calling(calls("b", "Bash", command="echo hi")), answering("Done."),
    ]
    first = await world.machine("home")
    await world.start(review=True)
    await world.decide("a")
    await world.asked("b")
    await first.die()
    await world.machine("home")
    await world.decide("b")

    done = await world.result()

    assert done["output"] == "Done."
    said = json.dumps(anthropic.requests[2]["messages"])
    assert "echo PLUM" in said and LOST in said


async def test_a_stop_ends_the_command_and_the_program(world, anthropic, calls):  # noqa: F811
    anthropic.replies = [
        calling(calls("a", "Bash", command="touch began; sleep 4; touch late")),
        answering("Done."),
    ]
    machine = await world.machine()
    await world.start()
    await world.there("began")
    await world.flow.signal(CodingFlow.stop)

    done = await world.result()
    await asyncio.sleep(4.5)

    assert done["stopped"] and len(anthropic.requests) == 1
    assert [path.name for path in world.root.iterdir()] == ["began"]
    assert len(machine.running()) == 1


async def test_a_run_that_continues_as_new_goes_on_where_it_was(
    world, anthropic, calls,  # noqa: F811
):
    anthropic.replies = [
        calling(calls("a", "Bash", command="echo x >> count")),
        calling(calls("b", "Bash", command="echo y >> count")), answering("Done."),
    ]
    await world.machine()
    await world.start(hand_off=True)

    done = await asyncio.wait_for(world.flow.result(), 30)

    assert done["output"] == "Done." and len(anthropic.requests) == 3
    assert (world.root / "count").read_text() == "x\ny\n"
    assert '"tool_use_id": "a"' in json.dumps(anthropic.requests[1]["messages"])


async def test_a_reply_the_api_could_not_give_is_asked_for_again(
    world, anthropic, calls,  # noqa: F811
):
    anthropic.replies = [
        calling(calls("a", "Bash", command="echo x >> count")), 529, answering("Done."),
    ]
    await world.machine()
    await world.start()

    done = await world.result()

    assert done["output"] == "Done." and len(anthropic.requests) == 3
    assert (world.root / "count").read_text() == "x\n"
    assert "echo x >> count" in json.dumps(anthropic.requests[2]["messages"])


@pytest.mark.parametrize("api", [True, False])
async def test_a_machine_dies_and_another_goes_on_with_the_projects_files(
    world, anthropic, calls, remote, monkeypatch, api,  # noqa: F811
):
    monkeypatch.setenv("REMOTE", str(remote))
    one, two = world.folder / "one" / "project", world.folder / "two" / "project"
    tool = "run" if api else "Bash"
    anthropic.replies = [
        calling(calls("a", tool, command="echo whole > done.txt")),
        calling(calls("b", tool, command="echo half >> done.txt; touch half; sleep 5; touch b")),
        calling(calls("c", tool, command="cat done.txt")),
        answering("Done."),
    ]
    first = await world.machine(root=one)
    await world.start(project="s", api=api)

    async def halfway():
        return (one / "half").exists()

    await world.until(halfway)
    await first.die()
    await world.machine(root=two)
    done = await world.result()

    assert done["output"] == "Done."
    read = done["results"]["c"][1]
    assert (two / "half").exists() == (two / "b").exists() == api
    assert read.removeprefix("Exit code 0\n").split() == (["whole", "half"] if api else ["whole"])
    assert git(remote, "show", "refs/ostro/s:done.txt").split() == (
        ["whole", "half"] if api else ["whole"]
    )
    if not api:
        assert LOST in done["results"]["b"][1]


async def test_a_run_continued_as_new_goes_on_with_its_files(
    world, anthropic, calls, remote, monkeypatch,  # noqa: F811
):
    monkeypatch.setenv("REMOTE", str(remote))
    root = world.folder / "one" / "project"
    anthropic.replies = [
        calling(calls("a", "run", command="echo one > a.txt")),
        calling(calls("b", "run", command="cat a.txt; echo two > b.txt")),
        answering("Done."),
    ]
    await world.machine(root=root)
    await world.start(project="s", api=True, hand_off=True)

    done = await asyncio.wait_for(world.flow.result(), 30)

    assert done["results"]["b"][1] == "Exit code 0\none\n"
    assert git(remote, "show", "refs/ostro/s:b.txt") == "two"


async def test_a_project_that_cannot_be_set_up_fails_the_run_and_says_why(
    world, monkeypatch,
):
    monkeypatch.setenv("REMOTE", str(world.folder / "gone"))
    await world.machine(root=world.folder / "one" / "project")
    await world.start(project="s", api=True)

    with pytest.raises(WorkflowFailureError) as failed:
        await asyncio.wait_for(world.flow.result(), 20)

    assert "git clone failed" in str(failed.value.cause.cause)
