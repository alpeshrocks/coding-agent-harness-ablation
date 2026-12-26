"""Rebuild results/summary.json, results/RESULTS.md and the README tables from raw rows.

Local rows live in results/raw/*.jsonl. Rows from the Colab notebook, if the lead has run
it, live in results/colab/*.jsonl and are reported in their own section; when that folder
is empty the section says "not yet run". Every table states how many tasks each cell has,
so a partial run is visible as such.
"""

from __future__ import annotations

import gzip
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

from harnessbench.harness import (
    BASH_MINIMAL,
    FREEHAND,
    PRESCRIPTIVE,
    PRESCRIPTIVE_SUMMARIZE,
    HarnessConfig,
    design,
    fraction,
    label,
)
from harnessbench.runner import load_rows
from harnessbench.stats import CellStat, cell_stats, main_effects, paired
from harnessbench.study import configs_for, model_label, model_order
from harnessbench.tasks import suite, suite_fingerprint

BEGIN, END = "<!-- results:begin -->", "<!-- results:end -->"
N_TASKS = len(suite())
ANCHOR_COLUMNS = [BASH_MINIMAL, FREEHAND, PRESCRIPTIVE, PRESCRIPTIVE_SUMMARIZE]
COMPARISONS = [
    (BASH_MINIMAL.key, PRESCRIPTIVE.key, "most prescriptive vs bash-only minimal"),
    (BASH_MINIMAL.key, FREEHAND.key, "adding notes and meter to bash-only minimal"),
    (PRESCRIPTIVE.key, PRESCRIPTIVE_SUMMARIZE.key, "summarization vs elision, prescriptive"),
]


def read_dir(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for f in sorted(path.glob("*.jsonl")):
        rows.extend(load_rows(f))
    fp = suite_fingerprint()
    return [r for r in rows if r.get("suite") == fp and not str(r.get("task", "")).startswith("D")]


def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def cell_text(c: CellStat | None) -> str:
    if c is None:
        return "not yet run"
    return f"{c.successes}/{c.n} ({pct(c.lo)} to {pct(c.hi)})"


def signed(x: float) -> str:
    return f"{100 * x:+.0f}"


def _models(rows: list[dict[str, Any]]) -> list[str]:
    return sorted({r["model"] for r in rows}, key=lambda m: (model_order(m), m))


def headline_table(rows: list[dict[str, Any]]) -> list[str]:
    cells = {(c.model, c.harness): c for c in cell_stats(rows)}
    head = "| Model | " + " | ".join(label(c) for c in ANCHOR_COLUMNS) + " |"
    out = [head, "| --- " * (len(ANCHOR_COLUMNS) + 1) + "|"]
    for m in _models(rows):
        vals = [cell_text(cells.get((m, c.key))) for c in ANCHOR_COLUMNS]
        out.append(f"| {model_label(m)} | " + " | ".join(vals) + " |")
    return out


def effects_table(rows: list[dict[str, Any]]) -> list[str]:
    models = _models(rows)
    effs = {m: {e.factor: e for e in main_effects(rows, m)} for m in models}
    out = ["| Component switched on | " + " | ".join(model_label(m) for m in models) + " |"]
    out.append("| --- " * (len(models) + 1) + "|")
    for factor in ("prompt", "actions", "plan", "context", "memory", "meter"):
        vals = []
        for m in models:
            e = effs[m][factor]
            vals.append(
                "not yet run"
                if e.n_tasks == 0
                else f"{signed(e.effect)} pts ({signed(e.lo)} to {signed(e.hi)}), {e.n_tasks} tasks"
            )
        out.append(f"| {FACTOR_NAMES[factor]} | " + " | ".join(vals) + " |")
    return out


FACTOR_NAMES = {
    "prompt": "procedural prompt",
    "actions": "typed tools instead of bash",
    "plan": "forced planning call",
    "context": "elision of old outputs",
    "memory": "notes file",
    "meter": "usage meter",
}


def full_table(rows: list[dict[str, Any]]) -> list[str]:
    shown = [BASH_MINIMAL, FREEHAND, *fraction(), PRESCRIPTIVE_SUMMARIZE]
    order = {c.key: i for i, c in enumerate(shown)}
    out = [
        "| Model | Harness | Key | Success | 95% Wilson | Mean tokens per episode "
        "| Tokens per success | Mean steps | Steps per success | Ended at step limit "
        "| Overflow ends | Invalid replies | Notes file written |",
        "| --- " * 13 + "|",
    ]
    stats = sorted(
        cell_stats(rows), key=lambda c: (model_order(c.model), c.model, order.get(c.harness, 99))
    )
    for c in stats:
        tps = f"{c.tokens_per_success:,.0f}" if c.tokens_per_success else "no successes"
        sps = f"{c.steps_per_success:.1f}" if c.steps_per_success else "no successes"
        out.append(
            f"| {model_label(c.model)} | {label(HarnessConfig.from_key(c.harness))} | {c.harness} "
            f"| {c.successes}/{c.n} | {pct(c.lo)} to {pct(c.hi)} | {c.mean_tokens:,.0f} | {tps} "
            f"| {c.mean_steps:.1f} | {sps} | {c.step_limit} | {c.overflow} "
            f"| {pct(c.invalid_rate)} of steps | {c.notes_used} |"
        )
    return out


def comparisons_table(rows: list[dict[str, Any]]) -> list[str]:
    out = [
        "| Model | Comparison | Tasks | Change in success | 95% bootstrap | Only second wins "
        "| Only first wins |",
        "| --- " * 7 + "|",
    ]
    for m in _models(rows):
        for a, b, text in COMPARISONS:
            p = paired(rows, m, a, b)
            if p is None:
                out.append(f"| {model_label(m)} | {text} | 0 | not yet run | | | |")
                continue
            out.append(
                f"| {model_label(m)} | {text} | {p.n_tasks} | {signed(p.diff)} pts "
                f"| {signed(p.lo)} to {signed(p.hi)} | {p.b_only} | {p.a_only} |"
            )
    return out


def category_table(rows: list[dict[str, Any]]) -> list[str]:
    tally: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    for r in rows:
        t = tally[(r["model"], r["category"])]
        t[0] += bool(r["success"])
        t[1] += 1
    out = ["| Model | shell | code | long |", "| --- | --- | --- | --- |"]
    for m in _models(rows):
        vals = []
        for cat in ("shell", "code", "long"):
            k, n = tally.get((m, cat), [0, 0])
            vals.append(f"{k}/{n}" if n else "not yet run")
        out.append(f"| {model_label(m)} | " + " | ".join(vals) + " |")
    return out


def endings_table(rows: list[dict[str, Any]]) -> list[str]:
    ends = ("done", "max_steps", "overflow", "budget", "model_error")
    out = ["| Model | " + " | ".join(ends) + " |", "| --- " * (len(ends) + 1) + "|"]
    for m in _models(rows):
        c = Counter(r["end"] for r in rows if r["model"] == m)
        out.append(f"| {model_label(m)} | " + " | ".join(str(c.get(e, 0)) for e in ends) + " |")
    return out


def coverage(rows: list[dict[str, Any]], *, full_design: bool = False) -> list[str]:
    out = []
    for m in _models(rows):
        keys = {c.key for c in design()} if full_design else set(configs_for(m))
        planned = len(keys) * N_TASKS
        n = sum(1 for r in rows if r["model"] == m and r["harness"] in keys)
        state = "complete" if n >= planned else "partial"
        out.append(f"- {model_label(m)}: {n} of {planned} planned episodes ({state}).")
    return out or ["- No episodes yet."]


def section(rows: list[dict[str, Any]], title: str, *, full_design: bool = False) -> list[str]:
    if not rows:
        return [f"## {title}", "", "Not yet run.", ""]
    hw = sorted({str(r.get("hardware", "")) for r in rows})
    loads = [float(r.get("loadavg_1m", 0)) for r in rows]
    return [
        f"## {title}",
        "",
        f"Hardware: {', '.join(hw)}. Load average (1 min) during episodes: "
        f"{min(loads):.1f} to {max(loads):.1f}.",
        "",
        *coverage(rows, full_design=full_design),
        "",
        "### Baselines and anchors",
        "",
        *headline_table(rows),
        "",
        "### Main effects from the 8-run fraction (success at level 1 minus level 0)",
        "",
        "Each effect is aliased with two-factor interactions; see the alias list below.",
        "",
        *effects_table(rows),
        "",
        "### Paired comparisons",
        "",
        *comparisons_table(rows),
        "",
        "### Every harness",
        "",
        *full_table(rows),
        "",
        "### Success by task category (all harnesses pooled)",
        "",
        *category_table(rows),
        "",
        "### How episodes ended",
        "",
        *endings_table(rows),
        "",
    ]


PARSE_ERRORS = ("error: no command found", "error: no tool call found", "error: unknown tool")


def failure_lines(root: Path) -> list[str]:
    """Count refused commands and unparseable replies in the recorded local transcripts."""
    counts: Counter[tuple[str, str, str]] = Counter()
    for f in sorted((root / "results" / "transcripts").glob("*.jsonl.gz")):
        with gzip.open(f, "rt") as g:
            for line in g:
                rec = json.loads(line)
                if str(rec.get("task", "")).startswith("D"):
                    continue
                for item in rec["transcript"]:
                    text = item["text"]
                    if item["role"] != "observation":
                        continue
                    if text.startswith("refused:"):
                        why = text.removeprefix("refused: ").split(";")[0][:60]
                        counts[(rec["model"], rec["harness"], f"refused: {why}")] += 1
                    elif text.startswith(PARSE_ERRORS):
                        what = text[7:].split(";")[0][:60]
                        counts[(rec["model"], rec["harness"], what)] += 1
    if not counts:
        return ["No recorded refusals or unparseable replies."]
    out = ["| Model | Harness | Observation | Count |", "| --- | --- | --- | --- |"]
    for (m, h, what), n in counts.most_common(25):
        out.append(f"| {model_label(m)} | {h} | {what} | {n} |")
    return out


def aliases_block() -> list[str]:
    from harnessbench.stats import ALIASES

    out = ["## Design", "", "Fraction (generators D = AB, E = AC, F = BC, resolution III):", ""]
    out += [f"- `{c.key}` {label(c)}" for c in fraction()]
    out += ["", "Two-factor aliases of each main effect:", ""]
    out += [f"- {FACTOR_NAMES[k]}: {v}" for k, v in ALIASES.items()]
    return [*out, ""]


def summary(rows: list[dict[str, Any]], colab: list[dict[str, Any]]) -> dict[str, Any]:
    def block(rs: list[dict[str, Any]]) -> dict[str, Any]:
        models = _models(rs)
        return {
            "cells": [asdict(c) for c in cell_stats(rs)],
            "effects": [asdict(e) for m in models for e in main_effects(rs, m)],
            "paired": [
                asdict(p)
                for m in models
                for a, b, _ in COMPARISONS
                if (p := paired(rs, m, a, b)) is not None
            ],
        }

    return {"suite": suite_fingerprint(), "local": block(rows), "colab": block(colab)}


def build_report(root: Path) -> str:
    rows = read_dir(root / "results" / "raw")
    colab = read_dir(root / "results" / "colab")
    res = root / "results"
    res.mkdir(parents=True, exist_ok=True)
    (res / "summary.json").write_text(json.dumps(summary(rows, colab), indent=2) + "\n")
    lines = [
        "# Results",
        "",
        "Generated by `hbench report` from the raw rows in `results/raw/` and `results/colab/`.",
        f"Suite fingerprint `{suite_fingerprint()}`, {N_TASKS} tasks, one greedy episode per "
        "task and harness.",
        "",
        *section(rows, "Local models on this Mac"),
        "## Refused commands and unparseable replies (local transcripts)",
        "",
        *failure_lines(root),
        "",
        *section(colab, "Colab GPU models", full_design=True),
        *aliases_block(),
    ]
    (res / "RESULTS.md").write_text("\n".join(lines) + "\n")
    readme = root / "README.md"
    if readme.exists():
        block = "\n".join(
            [
                BEGIN,
                *headline_table(rows),
                "",
                *effects_table(rows),
                "",
                *coverage(rows),
                END,
            ]
        )
        text = readme.read_text()
        if BEGIN in text and END in text:
            text = re.sub(
                re.escape(BEGIN) + ".*?" + re.escape(END), lambda _: block, text, flags=re.S
            )
            readme.write_text(text)
    return f"{len(rows)} local rows, {len(colab)} colab rows; wrote results/RESULTS.md"
