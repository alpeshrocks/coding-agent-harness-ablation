from __future__ import annotations

import itertools
from typing import Any

import pytest

from harnessbench.harness import (
    PRESCRIPTIVE,
    HarnessConfig,
    anchors,
    design,
    fraction,
    label,
)
from harnessbench.stats import cell_stats, main_effects, paired, wilson


def test_fraction_is_orthogonal_and_balanced() -> None:
    runs = [c.levels() for c in fraction()]
    assert len(set(runs)) == 8
    for i in range(6):
        assert sum(r[i] for r in runs) == 4
    for i, j in itertools.combinations(range(6), 2):
        pairs = {(r[i], r[j]) for r in runs}
        assert len(pairs) == 4  # every level combination appears, twice each


def test_fraction_generators_and_anchors() -> None:
    def pm(x: int) -> int:
        return 1 if x else -1

    for a, b, c, d, e, f in (cfg.levels() for cfg in fraction()):
        assert pm(d) == pm(a) * pm(b) and pm(e) == pm(a) * pm(c) and pm(f) == pm(b) * pm(c)
    assert PRESCRIPTIVE in fraction()
    assert all(x not in fraction() for x in anchors())
    assert len(design()) == 11 and len({c.key for c in design()}) == 11


def test_key_roundtrip() -> None:
    for c in design():
        assert HarnessConfig.from_key(c.key) == c
    with pytest.raises(ValueError, match="bad harness key"):
        HarnessConfig.from_key("0000s0")
    assert label(HarnessConfig.from_key("100001")) == "prompt+meter"


def test_wilson_known_values() -> None:
    lo, hi = wilson(0, 10)
    assert lo == 0.0 and abs(hi - 0.2775) < 1e-3
    lo, hi = wilson(5, 10)
    assert abs(lo - 0.2366) < 1e-3 and abs(hi - 0.7634) < 1e-3
    assert wilson(0, 0) == (0.0, 1.0)


def _row(model: str, harness: str, task: str, ok: bool, **kw: Any) -> dict[str, Any]:
    base = {
        "model": model,
        "harness": harness,
        "task": task,
        "category": "shell",
        "success": ok,
        "end": "done",
        "steps": 2,
        "prompt_tokens": 100,
        "output_tokens": 10,
        "invalid": 0,
        "refused": 0,
        "notes_written": False,
    }
    return base | kw


def test_cell_stats_tokens_per_success() -> None:
    rows = [_row("m", "000000", f"t{i}", i < 2) for i in range(4)]
    (c,) = cell_stats(rows)
    assert c.successes == 2 and c.n == 4
    assert c.tokens_per_success == 4 * 110 / 2 and c.steps_per_success == 4.0
    rows = [_row("m", "000000", "t0", False)]
    assert cell_stats(rows)[0].tokens_per_success is None


def test_main_effect_recovers_planted_factor() -> None:
    # Success exactly when the plan factor (index 2) is on: effect must be +1 for plan, 0 others.
    rows = [_row("m", c.key, f"t{i}", bool(c.levels()[2])) for c in fraction() for i in range(5)]
    effs = {e.factor: e for e in main_effects(rows, "m")}
    assert effs["plan"].effect == 1.0 and effs["plan"].n_tasks == 5
    assert all(effs[f].effect == 0.0 for f in ("prompt", "actions", "context", "memory", "meter"))


def test_main_effects_skip_incomplete_tasks() -> None:
    rows = [_row("m", c.key, "t0", True) for c in fraction()]
    rows.append(_row("m", fraction()[0].key, "t1", True))
    assert main_effects(rows, "m")[0].n_tasks == 1


def test_paired_counts() -> None:
    rows = [
        _row("m", "a", "t0", True),
        _row("m", "b", "t0", False),
        _row("m", "a", "t1", False),
        _row("m", "b", "t1", False),
        _row("m", "a", "t2", False),
        _row("m", "b", "t2", True),
        _row("m", "b", "t3", True),
    ]
    p = paired(rows, "m", "a", "b")
    assert p is not None and p.n_tasks == 3 and p.b_only == 1 and p.a_only == 1 and p.diff == 0.0
    assert paired(rows, "other", "a", "b") is None
