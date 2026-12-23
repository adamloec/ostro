"""Where Ostro's code is: what each part may import, so the core stays free of what plugs in."""

import ast
from importlib import import_module
from itertools import combinations
from pathlib import Path

import pytest

root = Path(__file__).parents[1]
ostro = root / "src" / "ostro"


def imported(path: Path) -> set[str]:
    """Return every module of Ostro's a file imports, wherever in the file it does."""
    text = path.read_text()
    if path.suffix == ".md":
        return {line.split()[1] for line in text.splitlines() if line.strip().startswith("from ")}
    found: set[str] = set()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.ImportFrom):
            found.add(node.module or "")
        elif isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
    return {name for name in found if name.split(".")[0] == "ostro"}


@pytest.mark.parametrize(
    ("part", "allowed"),
    [
        ("lib", {"lib"}),
        ("core", {"core", "lib"}),
        ("storage", {"storage", "core", "lib"}),
        ("protocols", {"protocols", "core", "lib"}),
        ("providers", {"providers", "protocols", "core", "lib"}),
        ("plugins", {"plugins", "core", "lib"}),
    ],
)
def test_a_part_imports_only_the_parts_it_builds_on(part, allowed):
    files = list((ostro / part).rglob("*.py"))
    strays = {
        f"{path.relative_to(ostro)} imports {name}"
        for path in files
        for name in imported(path)
        if [*name.split("."), ""][1] not in allowed
    }
    assert files
    assert not strays


def test_what_an_application_reads_never_reaches_into_the_core():
    shown = [root / "README.md", *(root / "examples").glob("*.py"), *(root / "harnesses").glob(
        "*/src/**/*.py",
    )]
    assert not {
        f"{path.relative_to(root)} imports {name}"
        for path in shown
        for name in imported(path)
        if name.startswith("ostro.core")
    }


def test_every_name_has_one_place_to_import_it_from():
    places = [
        "ostro",
        "ostro.plugins.durability",
        "ostro.protocols",
        "ostro.protocols.acp",
        "ostro.protocols.mcp",
        "ostro.providers",
        "ostro.storage",
    ]
    names = {place: set(import_module(place).__all__) for place in places}
    assert not [names[one] & names[other] for one, other in combinations(places, 2)
                if names[one] & names[other]]
