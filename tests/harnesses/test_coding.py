"""The coding harness: its tools on a workspace, and what it tells the model."""

import json
import subprocess

import pytest

from ostro import Agent, Text, ToolCall, ToolResult
from ostro.plugins.tools import ApprovalMode, Approvals
from ostro.plugins.workspaces import LocalWorkspace
from ostro.testing import Scripted, answering, calling
from ostro_coding import Coding


@pytest.fixture
async def repo(kernel, tmp_path):
    """Return a function loading the harness on a small repository, with its config."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "prices.py").write_text("def total(items):\n    return sum(items) * 2\n")
    (tmp_path / "src" / "tax.py").write_text("RATE = 0.2\n")
    (tmp_path / "README.md").write_text("Prices.\n")
    await kernel.load(LocalWorkspace(root=tmp_path))

    async def load(**fields) -> Coding:
        return await kernel.load(Coding(**fields))

    return load


async def test_every_run_gets_the_prompt_agents_md_skills_and_tools(kernel, repo, tmp_path):
    (tmp_path / "AGENTS.md").write_text("Run the tests with make test.\n")
    await repo()
    provider = Scripted(replies=[answering("Done.")])

    await Agent(provider=provider, instructions="Be brief.").run("Fix it.", kernel=kernel)

    prompt = provider.prompts[0]
    briefing = prompt.messages[0].text
    noted = f"{Coding.noting}\n\nRun the tests with make test."
    assert briefing.startswith(f"{Coding.prompt}\n\n{noted}\n\nBe brief.\n\nYou have these skills")
    assert [skill.name for skill in Coding.skills] == ["commit", "review-a-change"]
    assert all(f"- {skill.name}: {skill.description}" in briefing for skill in Coding.skills)
    named = [(spec.name, spec.reads_only) for spec in prompt.tools]
    assert named == [
        ("read", True), ("glob", True), ("grep", True),
        ("write", False), ("edit", False), ("run", False), ("skill", True),
    ]


async def test_read_mode_lets_the_harness_read_but_not_change_anything(kernel, repo, tmp_path):
    await repo()
    await kernel.load(Approvals(mode=ApprovalMode.READ))
    reading = ToolCall(id="1", name="read", arguments='{"path": "src/tax.py"}')
    writing = ToolCall(id="2", name="write", arguments='{"path": "src/tax.py", "content": ""}')
    provider = Scripted(replies=[calling(reading, writing), answering("RATE is 0.2.")])

    run = await Agent(provider=provider).run("Empty tax.py.", kernel=kernel)

    read = ToolResult(call_id="1", content=[Text(text="     1\tRATE = 0.2")])
    refused = ToolResult(call_id="2", content=[Text(text=Approvals.refused)], is_error=True)
    assert run.added[2].parts == [read, refused]
    assert (tmp_path / "src" / "tax.py").read_text() == "RATE = 0.2\n"


async def test_edit_mode_lets_the_harness_change_files_and_asks_to_run_commands(
    kernel, repo, tmp_path,
):
    asked = []

    async def ask(event) -> str | None:
        asked.append(Approvals.rule(event))
        return "No."

    await repo()
    await kernel.load(Approvals(mode=ApprovalMode.EDIT, root=tmp_path, review=ask))
    writing = ToolCall(id="1", name="write", arguments='{"path": "new.py", "content": "x = 1"}')
    running = ToolCall(id="2", name="run", arguments='{"command": "ls"}')
    replies = [calling(writing, running), answering("Wrote it.")]

    await Agent(provider=Scripted(replies=replies)).run("Go.", kernel=kernel)

    assert (tmp_path / "new.py").read_text() == "x = 1" and asked == ["run(ls)"]


async def test_read_numbers_each_line_and_reads_a_long_file_in_parts(repo, tmp_path):
    harness = await repo()
    (tmp_path / "long.txt").write_text("".join(f"line {n}\n" for n in range(1, 11)))

    assert await harness.read("src/prices.py") == (
        "     1\tdef total(items):\n     2\t    return sum(items) * 2"
    )
    assert await harness.read("long.txt", offset=3, limit=2) == (
        "     3\tline 3\n     4\tline 4\n(6 more lines)"
    )


async def test_glob_and_grep_find_files_and_lines_and_stay_inside(repo):
    harness = await repo()

    assert await harness.glob("src/**/*.py") == "src/prices.py\nsrc/tax.py"
    assert await harness.glob("*.md") == "README.md"
    assert await harness.grep("RATE|sum", "src") == (
        "src/prices.py:2:    return sum(items) * 2\nsrc/tax.py:1:RATE = 0.2"
    )
    assert await harness.grep("nowhere") == "No line matches"
    with pytest.raises(ValueError, match="outside the repository"):
        await harness.glob("../**/*")
    with pytest.raises(ValueError, match="outside the repository"):
        await harness.grep("root", "/etc")


async def test_searches_in_a_git_repository_leave_out_what_it_ignores_unless_asked(repo, tmp_path):
    harness = await repo()
    (tmp_path / ".gitignore").write_text("build/\n")
    for folder in ("build", "node_modules", "lib/deep"):
        (tmp_path / folder).mkdir(parents=True)
        (tmp_path / folder / "tax.py").write_text("RATE = 0.3\n")
    (tmp_path / "gone.py").write_text("RATE = 0.4\n")
    for command in ("git init -q", "git add src README.md gone.py", "rm gone.py"):
        subprocess.run(command, shell=True, check=True, cwd=tmp_path)

    assert await harness.glob("**/*.py") == "lib/deep/tax.py\nsrc/prices.py\nsrc/tax.py"
    assert await harness.grep("RATE") == "lib/deep/tax.py:1:RATE = 0.3\nsrc/tax.py:1:RATE = 0.2"
    assert await harness.glob("build/*.py") == "build/tax.py"
    assert await harness.grep("RATE", "build") == "build/tax.py:1:RATE = 0.3"
    assert await harness.grep("RATE", "build/tax.py") == "build/tax.py:1:RATE = 0.3"
    assert await harness.grep("RATE", "node_modules") == "node_modules/tax.py:1:RATE = 0.3"


async def test_searches_outside_git_leave_out_installed_packages_and_go_into_repositories(
    repo, tmp_path,
):
    harness = await repo()
    for folder in ("node_modules/pkg", "app/.venv/lib", "app/out", "app/src"):
        (tmp_path / folder).mkdir(parents=True)
        (tmp_path / folder / "tax.py").write_text("RATE = 0.3\n")
    (tmp_path / "app" / ".gitignore").write_text("out/\n")
    subprocess.run(["git", "init", "-q"], check=True, cwd=tmp_path / "app")

    assert await harness.glob("app/src/**") == "app/src/tax.py"
    assert await harness.grep("RATE", "app") == "app/src/tax.py:1:RATE = 0.3"
    assert await harness.grep("RATE", "node_modules/") == "node_modules/pkg/tax.py:1:RATE = 0.3"
    assert await harness.glob("**/src/*.py") == "app/src/tax.py\nsrc/prices.py\nsrc/tax.py"

    subprocess.run(["git", "init", "-q"], check=True, cwd=tmp_path)
    assert "app/src/tax.py" in await harness.glob("**/*.py")
    assert "app/src/tax.py:1:RATE = 0.3" in await harness.grep("RATE")


@pytest.mark.parametrize("in_git", [True, False])
async def test_searches_find_files_and_text_with_odd_characters(repo, tmp_path, in_git):
    harness = await repo()
    names = ["-e.py", "[slug]/it's.py", "a b/$HOME.py", "caf\u00e9.py"]
    for name in names:
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text("--it's \"5\" $HOME\n")
    if in_git:
        subprocess.run(["git", "init", "-q"], check=True, cwd=tmp_path)

    found = await harness.grep("--it's \"\\w\" \\$HOME\\b")

    assert found.splitlines() == [f"{name}:1:--it's \"5\" $HOME" for name in names]
    assert (await harness.glob("**/*.py")).splitlines() == [*names, "src/prices.py", "src/tax.py"]
    assert await harness.grep("5", "[slug]") == "[slug]/it's.py:1:--it's \"5\" $HOME"


async def test_a_search_says_how_much_it_left_out_and_why_it_failed(repo, tmp_path):
    harness = await repo()
    for number in range(1_201):
        (tmp_path / f"{number:04}.txt").write_text("a match\n")

    lines = (await harness.grep("a match")).splitlines()
    paths = (await harness.glob("*.txt")).splitlines()

    assert lines[:2] == ["0000.txt:1:a match", "0001.txt:1:a match"]
    assert len(lines) == len(paths) == Coding.found + 1
    assert lines[-1] == paths[-1] == "(1,001 more: narrow the search to see them)"
    (tmp_path / "pages.md").write_text("a page\f\n" * 150)
    assert (await harness.grep("a page")).count("a page") == 150
    assert "No such file" in await harness.grep("a match", "nowhere")
    unmatched = (await harness.grep("(", "src")).lower()
    assert "parenthes" in unmatched or "unmatched (" in unmatched


async def test_a_search_that_runs_out_of_time_says_so(repo):
    harness = await repo(timeout_seconds=0.001)

    with pytest.raises(TimeoutError, match="0.001 seconds"):
        await harness.grep("RATE")
    with pytest.raises(TimeoutError, match="0.001 seconds"):
        await harness.glob("**/*.py")


async def test_edit_replaces_text_found_once_and_refuses_what_is_missing_or_repeated(
    repo, tmp_path,
):
    harness = await repo()

    await harness.edit("src/prices.py", "* 2", "* 3")

    assert "return sum(items) * 3" in (tmp_path / "src" / "prices.py").read_text()
    with pytest.raises(ValueError, match="does not hold"):
        await harness.edit("src/prices.py", "* 2", "* 4")
    await harness.write("twice.txt", "a a")
    with pytest.raises(ValueError, match="2 times"):
        await harness.edit("twice.txt", "a", "b")
    await harness.edit("twice.txt", "a", "b", every=True)
    assert (tmp_path / "twice.txt").read_text() == "b b"


async def test_run_reports_the_exit_code_and_cuts_long_output_in_the_middle(repo):
    harness = await repo(output_chars=40)

    assert await harness.run("echo hi; exit 4") == "Exit code 4\nhi\n"
    long = await harness.run("printf 'a%.0s' $(seq 100); printf 'END'")
    assert long.startswith("Exit code 0\naaaaaaaaaa\n[63 characters cut]\n")
    assert long.endswith("aEND")


async def test_a_model_fixes_a_bug_through_the_tools(kernel, repo, tmp_path):
    await repo()
    fixing = ToolCall(
        id="1",
        name="edit",
        arguments='{"path": "src/prices.py", "old": "* 2", "new": ""}',
    )
    checking = ToolCall(id="2", name="run", arguments='{"command": "grep -c sum src/prices.py"}')
    provider = Scripted(replies=[calling(fixing), calling(checking), answering("Fixed.")])

    run = await Agent(provider=provider).run("total doubles the sum: fix it.", kernel=kernel)

    assert (tmp_path / "src" / "prices.py").read_text().endswith("return sum(items) \n")
    checked = ToolResult(call_id="2", content=[Text(text="Exit code 0\n1\n")])
    assert run.added[4].parts == [checked]


async def test_changes_in_one_reply_happen_in_the_order_the_model_sent_them(
    kernel, repo, tmp_path,
):
    await repo()
    path = "src/tax.py"
    sent = [
        ("read", {"path": path}),
        ("run", {"command": f"sleep 0.1; cat {path}"}),
        ("edit", {"path": path, "old": "RATE", "new": "VAT"}),
        ("edit", {"path": path, "old": "0.2", "new": "0.25"}),
        ("run", {"command": f"cat {path}"}),
        ("read", {"path": path}),
    ]
    calls = [
        ToolCall(id=str(at), name=name, arguments=json.dumps(arguments))
        for at, (name, arguments) in enumerate(sent)
    ]
    provider = Scripted(replies=[calling(*calls), answering("Done.")])

    run = await Agent(provider=provider).run("Raise the rate.", kernel=kernel)

    assert [part.content[0].text for part in run.added[2].parts] == [
        "     1\tRATE = 0.2",
        "Exit code 0\nRATE = 0.2\n",
        "Edited src/tax.py",
        "Edited src/tax.py",
        "Exit code 0\nVAT = 0.25\n",
        "     1\tVAT = 0.25",
    ]
