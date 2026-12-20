"""Harbor: the coding harness's workspace in a task's container, and what a trial reports."""

import asyncio
import shutil
from pathlib import Path
from typing import cast

import pytest
from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.models.agent.context import AgentContext

from ostro.messages import Usage
from ostro_coding.harbor import HarborWorkspace, HarborWorkspaceConfig, OstroCoding


class Container:
    """Stands in for a Harbor environment: commands run in bash on this machine."""

    def __init__(self, timing: bool = False, late: bool = False) -> None:
        self.timing = timing
        self.late = late

    async def exec(
        self, command: str, cwd: str | None = None, timeout_sec: int | None = None,
    ) -> ExecResult:
        if command == "command -v timeout":
            return ExecResult(return_code=0 if self.timing else 1)
        if self.late:
            raise RuntimeError(f"Command timed out after {timeout_sec} seconds")
        process = await asyncio.create_subprocess_exec(
            "bash", "-c", command, cwd=cwd,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        out, err = await process.communicate()
        code = process.returncode or 0
        return ExecResult(stdout=out.decode(), stderr=err.decode(), return_code=code)

    async def is_file(self, path: str) -> bool:
        return Path(path).is_file()

    async def download_file(self, source_path: str, target_path: Path) -> None:
        shutil.copyfile(source_path, target_path)

    async def upload_file(self, source_path: Path, target_path: str) -> None:
        shutil.copyfile(source_path, target_path)


@pytest.fixture
async def container(kernel, tmp_path):
    """Return a function loading the workspace on a stand-in container rooted at ``tmp_path``."""

    async def load(**fields) -> HarborWorkspace:
        environment = cast("BaseEnvironment", Container(**fields))
        config = HarborWorkspaceConfig(environment=environment, root=str(tmp_path))
        return await kernel.load(HarborWorkspace, config)

    return load


async def test_files_are_read_and_written_from_the_root_or_any_absolute_path(container, tmp_path):
    workspace = await container()
    elsewhere = tmp_path / "elsewhere" / "notes.txt"

    await workspace.write("app/main.py", b"print(1)\n")
    await workspace.write(str(elsewhere), b"anywhere")

    assert (tmp_path / "app" / "main.py").read_bytes() == b"print(1)\n"
    assert await workspace.read("app/main.py") == b"print(1)\n"
    assert await workspace.read(str(elsewhere)) == b"anywhere"
    with pytest.raises(FileNotFoundError):
        await workspace.read("missing.txt")


async def test_a_command_runs_at_the_root_with_its_errors_in_its_output(container, tmp_path):
    workspace = await container()
    (tmp_path / "here.txt").write_text("found")

    ran = await workspace.execute("cat here.txt; echo; echo oops >&2; exit 3", 10)

    assert ran.exit_code == 3 and ran.output == "found\noops\n"


async def test_a_command_harbor_gives_up_on_reports_no_exit_code(container):
    workspace = await container(late=True)

    ran = await workspace.execute("sleep 600", 1)

    assert ran.exit_code is None and ran.output == ""


def test_a_trial_reports_input_tokens_with_the_cached_ones_and_the_cost():
    context = AgentContext()
    used = Usage(input_tokens=100, output_tokens=20, cache_read_tokens=50, cache_write_tokens=10)

    OstroCoding.count(context, used.model_copy(update={"cost_usd": 0.25}))

    assert (context.n_input_tokens, context.n_cache_tokens) == (160, 50)
    assert (context.n_output_tokens, context.cost_usd) == (20, 0.25)
