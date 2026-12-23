"""The local workspace: files in one folder, and commands run in it that end with their shell."""

import asyncio
import os
import signal
import sys
import time

import pytest

from ostro.plugins.workspaces import BaseWorkspace, LocalWorkspace


@pytest.fixture
async def workspace(kernel, tmp_path) -> LocalWorkspace:
    return await kernel.load(LocalWorkspace(root=tmp_path))


async def test_it_is_the_kernels_workspace(kernel, workspace):
    assert kernel.root.get(BaseWorkspace) is workspace


async def test_a_file_written_reads_back_with_its_folders_made(workspace, tmp_path):
    await workspace.write("notes/today.md", b"Ship it.")

    assert await workspace.read("notes/today.md") == b"Ship it."
    assert (tmp_path / "notes" / "today.md").read_bytes() == b"Ship it."


async def test_a_path_out_of_the_folder_is_refused_even_through_a_link(workspace, tmp_path):
    (tmp_path / "outside").symlink_to(tmp_path.parent)

    with pytest.raises(ValueError, match="outside the workspace"):
        await workspace.read("../secrets.txt")
    with pytest.raises(ValueError, match="outside the workspace"):
        await workspace.write("outside/planted.txt", b"no")


async def test_a_command_runs_in_the_folder_and_reports_its_exit_and_all_it_wrote(
    workspace, tmp_path,
):
    (tmp_path / "here.txt").write_text("found")

    ran = await workspace.execute("cat here.txt; echo; echo oops >&2; exit 3", 10)

    assert ran.exit_code == 3
    assert ran.output == "found\noops\n"


async def test_a_command_past_its_time_is_stopped_with_what_it_wrote_so_far(workspace):
    started = time.perf_counter()

    ran = await workspace.execute("echo started; sleep 30", 0.3)

    assert ran.exit_code is None and ran.output == "started\n"
    assert time.perf_counter() - started < 5


async def test_nothing_a_command_starts_in_the_background_outlives_it(workspace):
    started = time.perf_counter()
    ran = await workspace.execute("sleep 30 & echo $!", 10)
    left = int(ran.output)
    assert time.perf_counter() - started < 5

    for _ in range(40):
        try:
            os.kill(left, 0)
        except ProcessLookupError:
            break
        await asyncio.sleep(0.05)
    else:
        pytest.fail("The background process is still running")
    assert ran.exit_code == 0


async def test_a_process_that_left_the_commands_session_does_not_hold_it_up(workspace):
    detached = "import os, time; os.setsid(); print(os.getpid(), flush=True); time.sleep(30)"
    started = time.perf_counter()

    ran = await workspace.execute(f"{sys.executable} -c '{detached}' & sleep 1", 10)

    os.kill(int(ran.output), signal.SIGKILL)
    assert ran.exit_code == 0 and time.perf_counter() - started < 5
