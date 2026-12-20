"""Reports: a run's rows, summed up in Markdown and kept with the raw rows as JSON."""

import json
import platform
import subprocess
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

from benchmarks.live import Row


def middle(values: Sequence[float], share: float = 0.5) -> float:
    """Return the value ``share`` of the way through ``values``, sorted: the median by default."""
    ordered = sorted(values)
    if not ordered:
        return 0.0
    return ordered[min(len(ordered) - 1, int(share * len(ordered)))]


def versions() -> dict[str, str]:
    """Return the versions a report is of: Ostro's commit, pydantic-ai's release, Python's."""
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        cwd=Path(__file__).parent,
        check=False,
    ).stdout.strip()
    return {
        "ostro": commit or "unknown",
        "pydantic-ai": version("pydantic-ai-slim"),
        "python": platform.python_version(),
    }


def line(rows: Sequence[Row]) -> list[str]:
    """Return one table row of measures over ``rows``: pass rate first, then the medians."""
    count = len(rows) or 1
    rounds: dict[int, list[Row]] = {}
    for row in rows:
        rounds.setdefault(row.round, []).append(row)
    shares = [sum(row.passed for row in group) / len(group) for group in rounds.values()]
    spread = f" ({min(shares):.0%}–{max(shares):.0%})" if len(shares) > 1 else ""
    sends = [row.first_request for row in rows if row.first_request is not None]
    firsts = [row.first_byte for row in rows if row.first_byte is not None]
    return [
        f"{sum(row.passed for row in rows) / count:.1%}{spread}",
        str(sum(bool(row.error) for row in rows)),
        f"{middle([row.seconds for row in rows]):.2f}",
        f"{middle([row.seconds for row in rows], 0.9):.2f}",
        f"{middle(sends) * 1000:.1f}",
        f"{middle(firsts):.2f}",
        f"{sum(row.requests for row in rows) / count:.2f}",
        f"{sum(row.tool_calls for row in rows) / count:.2f}",
        f"{sum(row.input_tokens for row in rows) / count:,.0f}",
        f"{sum(row.output_tokens for row in rows) / count:,.0f}",
        f"{sum(row.cost_usd for row in rows) / count:.5f}",
        f"{sum(row.cost_usd for row in rows):.4f}",
    ]


def table(headings: list[str], body: list[list[str]]) -> str:
    """Return a Markdown table."""
    lines = ["| " + " | ".join(headings) + " |", "|" + "---|" * len(headings)]
    return "\n".join(lines + ["| " + " | ".join(cells) + " |" for cells in body])


def paired(rows: Sequence[Row], baseline: str) -> list[list[str]]:
    """Return, for each other framework, how it fared against ``baseline`` on the same runs.

    A pair is one case, one round, one model, run by both. Each row gives the share of pairs
    the baseline finished first, the median of the other's time over the baseline's, the median
    first byte ratio, the median share of extra input tokens, the other's total cost over the
    baseline's, and how many more requests it sent per run.
    """
    runs: dict[tuple[str, str, str, int], dict[str, Row]] = {}
    for row in rows:
        runs.setdefault((row.model, row.suite, row.case, row.round), {})[row.framework] = row
    others = sorted({row.framework for row in rows} - {baseline})
    body = []
    for other in others:
        both = [
            (pair[baseline], pair[other])
            for pair in runs.values()
            if baseline in pair
            and other in pair
            and not pair[baseline].error
            and not pair[other].error
        ]
        if not both:
            continue
        firsts = [
            theirs.first_byte / ours.first_byte
            for ours, theirs in both
            if ours.first_byte and theirs.first_byte
        ]
        tokens = [
            (theirs.input_tokens - ours.input_tokens) / ours.input_tokens
            for ours, theirs in both
            if ours.input_tokens
        ]
        cost = sum(ours.cost_usd for ours, _ in both)
        requests = sum(theirs.requests - ours.requests for ours, theirs in both) / len(both)
        body.append(
            [
                other,
                str(len(both)),
                f"{sum(ours.seconds < theirs.seconds for ours, theirs in both) / len(both):.0%}",
                f"{middle([theirs.seconds / ours.seconds for ours, theirs in both]):.3f}×",
                f"{middle(firsts):.3f}×",
                f"{middle(tokens):+.1%}",
                f"{sum(theirs.cost_usd for _, theirs in both) / cost:.3f}×" if cost else "–",
                f"{requests:+.2f}",
                f"{sum(ours.passed for ours, _ in both) / len(both):.1%} / "
                f"{sum(theirs.passed for _, theirs in both) / len(both):.1%}",
            ],
        )
    return body


def markdown(rows: Sequence[Row], meta: dict[str, Any]) -> str:
    """Return the report in Markdown.

    It gives the setup, then for each model the overall, paired and per-suite tables, and the
    failures.
    """
    measures = [
        "passed",
        "errors",
        "median s",
        "p90 s",
        "first request ms",
        "first byte s",
        "requests",
        "tool calls",
        "in tok",
        "out tok",
        "$ / run",
        "$ total",
    ]
    parts = [
        f"# Benchmark {meta['started']}",
        "",
        f"Models: {', '.join(meta['models'])}. Frameworks: {', '.join(meta['frameworks'])}. "
        f"{meta['cases']} cases in {len(meta['suites'])} suites, {meta['rounds']} round(s), "
        f"{meta['concurrency']} pairs at once. {len(rows)} runs in {meta['minutes']:.1f} minutes.",
        "",
        "Versions: "
        + ", ".join(f"{name} {value}" for name, value in meta["versions"].items())
        + ".",
        "",
        "Every framework runs the same cases, tools, prompts and model, each the way its own "
        "documentation does, with its defaults, streaming; pydantic-ai-tuned is pydantic-ai set "
        "to do what Ostro does by default: no stored responses on OpenAI, cached prompts on "
        "Anthropic, a failed tool or answer retried within the turn limit, and native "
        "structured output. A framework "
        "named ostro+<lever> is Ostro with one thing it sends the model changed; its paired "
        "row is that lever's effect. A case's frameworks run back to back, taking turns going "
        "first. Times are medians; the pass rate's range spans the rounds. First request is "
        "how long a run takes to send its first request, the framework's own work before the "
        "network; first byte adds the network and the model.",
    ]
    for model in meta["models"]:
        mine = [row for row in rows if row.model == model]
        parts += ["", f"## {model}", "", "### Overall", ""]
        overall = [
            [framework, *line([r for r in mine if r.framework == framework])]
            for framework in meta["frameworks"]
        ]
        parts.append(table(["framework", *measures], overall))
        if "ostro" in meta["frameworks"] and len(meta["frameworks"]) > 1:
            parts += ["", "### Paired with Ostro", ""]
            parts.append(
                table(
                    [
                        "framework",
                        "pairs",
                        "Ostro faster",
                        "time vs Ostro",
                        "first byte vs Ostro",
                        "extra in tok",
                        "cost vs Ostro",
                        "requests vs Ostro",
                        "passed (Ostro / it)",
                    ],
                    paired(mine, "ostro"),
                ),
            )
        parts += ["", "### By suite", ""]
        bysuite = [
            [
                suite,
                framework,
                *line([r for r in mine if r.suite == suite and r.framework == framework]),
            ]
            for suite in meta["suites"]
            for framework in meta["frameworks"]
        ]
        parts.append(table(["suite", "framework", *measures], bysuite))
        failed = [row for row in mine if not row.passed]
        if failed:
            parts += ["", "### Failures", ""]
            parts.append(
                table(
                    ["case", "framework", "round", "why", "answer"],
                    [
                        [
                            f"{row.suite}.{row.case}",
                            row.framework,
                            str(row.round),
                            (row.error or "; ".join(row.failed or [])).replace("|", "\\|")[:160],
                            row.answer.replace("|", "\\|").replace("\n", " ")[:120],
                        ]
                        for row in sorted(
                            failed, key=lambda row: (row.suite, row.case, row.framework),
                        )
                    ],
                ),
            )
    return "\n".join(parts) + "\n"


def save(rows: Sequence[Row], meta: dict[str, Any]) -> Path:
    """Write the rows as JSON and the report as Markdown, and return the report's path."""
    folder = Path(__file__).parent / "results"
    folder.mkdir(exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    name = f"{stamp}-{meta['label']}" if meta.get("label") else stamp
    (folder / f"{name}.json").write_text(
        json.dumps({"meta": meta, "rows": [asdict(row) for row in rows]}, indent=1) + "\n",
    )
    report = folder / f"{name}.md"
    report.write_text(markdown(rows, meta))
    return report


def keep(text: str, label: str) -> Path:
    """Write a Markdown report to ``results/``, stamped with the time, and return its path."""
    folder = Path(__file__).parent / "results"
    folder.mkdir(exist_ok=True)
    path = folder / f"{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}-{label}.md"
    path.write_text(text)
    return path


def now() -> str:
    """Return the time now, in UTC, as reports show it."""
    return datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")

