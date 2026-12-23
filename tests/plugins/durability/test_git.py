"""Projects kept in git: real repositories, one for each machine and a bare one for the remote."""

import subprocess
from pathlib import Path

import pytest

from ostro.lib.exceptions import GitError
from ostro.plugins.durability import GitProject


def git(at: Path, *command: str) -> str:
    who = ["-c", "user.name=Ada", "-c", "user.email=ada@example.com"]
    done = subprocess.run(["git", *who, *command], cwd=at, capture_output=True, check=True)
    return done.stdout.decode().strip()


@pytest.fixture
def remote(tmp_path) -> Path:
    """A bare repository with one commit on main."""
    first = tmp_path / "first"
    first.mkdir()
    git(first, "init", "--quiet", "--initial-branch=main")
    for name, text in {"a.py": "a = 1\n", "old.py": "", ".gitignore": "made/\n"}.items():
        (first / name).write_text(text)
    git(first, "add", ".")
    git(first, "commit", "--quiet", "-m", "First")
    git(tmp_path, "clone", "--quiet", "--bare", str(first), "remote.git")
    return tmp_path / "remote.git"


@pytest.fixture
def machine(tmp_path, remote):
    """Return the project as a machine has it, by the machine's name."""
    def on(name: str, **fields) -> GitProject:
        return GitProject(root=tmp_path / name / "project", url=str(remote), **fields)
    return on


def files(project: GitProject) -> dict[str, str]:
    """Return every file in the project but git's own."""
    found = (path for path in project.root.rglob("*") if path.is_file())
    return {
        str(path.relative_to(project.root)): path.read_text()
        for path in found if ".git" not in path.relative_to(project.root).parts
    }


async def test_another_machine_goes_on_with_every_file_commit_and_branch(machine, remote):
    one, two = machine("one"), machine("two")
    await one.open("s")
    git(one.root, "switch", "--quiet", "-c", "fix")
    (one.root / "a.py").write_text("a = 2\n")
    git(one.root, "commit", "--quiet", "-am", "Second")
    (one.root / "a.py").write_text("a = 3\n")
    (one.root / "new").mkdir()
    (one.root / "new" / "b.py").write_text("b = 1\n")
    (one.root / "old.py").unlink()
    (one.root / "made").mkdir()
    (one.root / "made" / "big").write_text("x")
    status = git(one.root, "status", "--short")
    await one.save("1")
    assert git(one.root, "status", "--short") == status

    await two.open("s")

    assert files(two) == {
        "a.py": "a = 3\n", "new/b.py": "b = 1\n", ".gitignore": "made/\n",
    }
    assert git(two.root, "log", "--format=%s") == "Second\nFirst"
    assert git(two.root, "branch", "--show-current") == "fix"
    assert git(two.root, "status", "--short") == status
    assert git(remote, "branch", "--format=%(refname:short)") == "main"
    assert git(remote, "log", "-1", "--format=%s", "main") == "First"


async def test_what_no_checkpoint_holds_is_gone_when_the_run_goes_on_and_kept_aside(machine):
    one = machine("one")
    await one.open("s")
    (one.root / "a.py").write_text("whole\n")
    await one.save("1")
    (one.root / "a.py").write_text("half")
    (one.root / "half.py").write_text("half")
    (one.root / ".git" / "index.lock").touch()

    await machine("one").open("s")

    assert files(one)["a.py"] == "whole\n" and "half.py" not in files(one)
    [aside] = git(one.root, "for-each-ref", "--format=%(refname)", "refs/ostro-replaced").split()
    assert git(one.root, "show", f"{aside}:half.py") == "half"


async def test_a_step_done_again_starts_from_before_it(machine):
    one, two = machine("one"), machine("two")
    await one.open("s")
    (one.root / "a.py").write_text("1\n")
    await one.save("1")
    (one.root / "a.py").write_text("1\n2\n")
    await one.save("2")

    await two.open("s")
    await two.undo("1")
    assert files(two)["a.py"] == "1\n2\n"
    await two.undo("2")
    assert files(two)["a.py"] == "1\n"
    (two.root / "a.py").write_text("1\ntwo\n")
    await two.save("2")
    await machine("three").open("s")
    assert files(machine("three"))["a.py"] == "1\ntwo\n"


async def test_nothing_is_pushed_when_nothing_changed(machine, remote):
    one = machine("one")
    await one.open("s")
    before = git(remote, "rev-parse", "refs/ostro/s")
    await one.save("1")
    assert git(remote, "rev-parse", "refs/ostro/s") == before


async def test_a_machine_that_lost_the_run_cannot_write_over_the_one_that_has_it(
    machine, monkeypatch,
):
    monkeypatch.setattr(GitProject, "tries", 1)
    one, two = machine("one"), machine("two")
    await one.open("s")
    await two.open("s")
    (two.root / "a.py").write_text("two\n")
    await two.save("2")
    (one.root / "a.py").write_text("one\n")

    with pytest.raises(GitError, match="git push failed"):
        await one.save("1")

    await machine("three").open("s")
    assert files(machine("three"))["a.py"] == "two\n"


async def test_setup_runs_once_in_each_folder_with_the_checkpoints_files(machine):
    setup = "mkdir -p made && cat a.py >> made/log"
    one, two = machine("one", setup=setup), machine("two", setup=setup)
    await one.open("s")
    (one.root / "a.py").write_text("a = 2\n")
    await one.save("1")
    await machine("one", setup=setup).open("s")
    await two.open("s")

    assert files(one)["made/log"] == "a = 1\n"
    assert files(two)["made/log"] == "a = 2\n"


async def test_a_setup_that_fails_says_why_and_is_run_again(machine):
    with pytest.raises(GitError, match="no such package"):
        await machine("one", setup="echo no such package; exit 1").open("s")

    await machine("one", setup="mkdir made && touch made/done").open("s")

    assert "made/done" in files(machine("one"))


async def test_a_folder_that_is_no_repository_and_a_remote_that_is_gone_are_refused(
    tmp_path, machine,
):
    with pytest.raises(GitError, match="has no url"):
        await GitProject(root=tmp_path).open("s")
    with pytest.raises(GitError, match="git clone failed"):
        await GitProject(root=tmp_path / "p", url=str(tmp_path / "gone")).open("s")
    assert not [path for path in tmp_path.iterdir() if path.name.startswith(".p-")]


async def test_a_detached_head_stays_so_and_any_name_can_be_kept(machine):
    one, two = machine("one"), machine("two")
    await one.open("a chat: 1/2")
    git(one.root, "checkout", "--quiet", "--detach")
    (one.root / "a.py").write_text("free\n")
    await one.save("1")

    await two.open("a chat: 1/2")

    assert git(two.root, "branch", "--show-current") == "" and files(two)["a.py"] == "free\n"
