"""The coding harness: its tools on a workspace, and what it tells the model."""

import pytest

from ostro import Agent
from ostro.messages import Text, ToolCall, ToolResult
from ostro.plugins.tools import ApprovalMode, Approvals
from ostro.plugins.workspaces import LocalWorkspace
from ostro_coding import Coding
from tests.scripted import Scripted, answering, calling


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


async def test_named_after_a_workspace_on_an_agent_the_harness_needs_no_kernel(repo, tmp_path):
    reading = ToolCall(id="1", name="read", arguments='{"path": "src/tax.py"}')
    provider = Scripted(replies=[calling(reading), answering("RATE is 0.2.")])
    agent = Agent(provider=provider, plugins=[LocalWorkspace(root=tmp_path), Coding()])

    run = await agent.run("What is RATE?")

    read = ToolResult(call_id="1", content=[Text(text="     1\tRATE = 0.2")])
    assert run.added[2].parts == [read]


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
