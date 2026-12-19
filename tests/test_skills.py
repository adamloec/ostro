"""Skills: read from their folders, listed for the model, and opened through the skill tool."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from ostro import Skill
from ostro.messages import Text, ToolCall


@pytest.fixture
def folder(tmp_path) -> Path:
    """A skill folder: a SKILL.md with frontmatter, and a reference file it points to."""
    skill = tmp_path / "forms"
    (skill / "reference").mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\n"
        "name: pdf-forms\n"
        'description: "Fill in PDF forms: use when asked to complete one."\n'
        "license: MIT\n"
        "---\n"
        "Read reference/fields.md, then fill each field.\n",
    )
    (skill / "reference" / "fields.md").write_text("Dates are written as YYYY-MM-DD.\n")
    return skill


def test_a_skill_is_named_and_described_by_its_frontmatter(folder):
    skill = Skill.load(folder)

    assert skill.name == "pdf-forms"
    assert skill.description == "Fill in PDF forms: use when asked to complete one."
    assert skill.directory == folder


def test_a_skill_needs_frontmatter_with_a_name_and_a_description(tmp_path):
    bare = tmp_path / "bare"
    bare.mkdir()
    (bare / "SKILL.md").write_text("Just text.\n")
    nameless = tmp_path / "nameless"
    nameless.mkdir()
    (nameless / "SKILL.md").write_text("---\ndescription: Something.\n---\nBody.\n")

    with pytest.raises(ValueError, match="frontmatter"):
        Skill.load(bare)
    with pytest.raises(ValidationError, match="name"):
        Skill.load(nameless)


def test_the_catalog_lists_each_skill_and_is_empty_without_any(folder):
    catalog = Skill.catalog([Skill.load(folder)])

    assert "- pdf-forms: Fill in PDF forms: use when asked to complete one." in catalog
    assert Skill.catalog([]) == ""


async def test_the_skill_tool_reads_a_skill_and_the_files_in_its_folder(folder):
    reader = Skill.tool([Skill.load(folder)])

    opening = '{"name": "pdf-forms"}'
    pointed = '{"name": "pdf-forms", "file": "reference/fields.md"}'

    instructions = await reader.run(ToolCall(id="1", name="skill", arguments=opening))
    reference = await reader.run(ToolCall(id="2", name="skill", arguments=pointed))

    assert instructions.content == [Text(text=(folder / "SKILL.md").read_text())]
    assert reference.content == [Text(text="Dates are written as YYYY-MM-DD.\n")]


@pytest.mark.parametrize(
    "arguments",
    ['{"name": "pdf-forms", "file": "../outside.md"}', '{"name": "tax-forms"}'],
)
async def test_the_skill_tool_refuses_files_outside_a_skill_and_unknown_skills(
    folder, tmp_path, arguments,
):
    (tmp_path / "outside.md").write_text("Secret.\n")
    reader = Skill.tool([Skill.load(folder)])

    result = await reader.run(ToolCall(id="1", name="skill", arguments=arguments))

    assert result.is_error
    assert "Secret" not in str(result.content)
