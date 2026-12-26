"""Success rates with Wilson intervals, paired comparisons and fractional-factorial effects.

Intervals for differences come from a bootstrap over tasks, because the same 36 tasks are
run under every harness: resampling tasks keeps each task's pairing intact.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from harnessbench.harness import FACTORS, fraction

Z95 = 1.959964

# Two-factor aliases of each main effect under D = AB, E = AC, F = BC.
ALIASES = {
    "prompt": "actions x context, plan x memory",
    "actions": "prompt x context, plan x meter",
    "plan": "prompt x memory, actions x meter",
    "context": "prompt x actions, memory x meter",
    "memory": "prompt x plan, context x meter",
    "meter": "actions x plan, context x memory",
}


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


@dataclass(frozen=True)
class CellStat:
    model: str
    harness: str
    n: int
    successes: int
    rate: float
    lo: float
    hi: float
    mean_steps: float
    mean_tokens: float
    step_limit: int
    tokens_per_success: float | None
    steps_per_success: float | None
    overflow: int
    invalid_rate: float
    refused_rate: float
    notes_used: int


def cell_stats(rows: Sequence[dict[str, Any]]) -> list[CellStat]:
    by: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by[(r["model"], r["harness"])].append(r)
    out = []
    for (model, harness), rs in sorted(by.items()):
        n = len(rs)
        k = sum(bool(r["success"]) for r in rs)
        lo, hi = wilson(k, n)
        tokens = sum(int(r["prompt_tokens"]) + int(r["output_tokens"]) for r in rs)
        steps = sum(int(r["steps"]) for r in rs)
        out.append(
            CellStat(
                model=model,
                harness=harness,
                n=n,
                successes=k,
                rate=k / n,
                lo=lo,
                hi=hi,
                mean_steps=steps / n,
                mean_tokens=tokens / n,
                step_limit=sum(r["end"] == "max_steps" for r in rs),
                tokens_per_success=tokens / k if k else None,
                steps_per_success=steps / k if k else None,
                overflow=sum(r["end"] == "overflow" for r in rs),
                invalid_rate=sum(int(r["invalid"]) for r in rs) / max(1, steps),
                refused_rate=sum(int(r["refused"]) for r in rs) / max(1, steps),
                notes_used=sum(bool(r["notes_written"]) for r in rs),
            )
        )
    return out


def _matrix(rows: Iterable[dict[str, Any]], model: str) -> dict[str, dict[str, float]]:
    """task -> harness -> success (0/1) for one model."""
    m: dict[str, dict[str, float]] = defaultdict(dict)
    for r in rows:
        if r["model"] == model:
            m[r["task"]][r["harness"]] = float(bool(r["success"]))
    return m


def _boot(per_task: list[float], iters: int = 4000, seed: int = 0) -> tuple[float, float]:
    if not per_task:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(per_task)
    means = sorted(sum(per_task[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return (means[int(0.025 * iters)], means[int(0.975 * iters) - 1])


@dataclass(frozen=True)
class Paired:
    model: str
    a: str
    b: str
    n_tasks: int
    diff: float  # success(b) - success(a)
    lo: float
    hi: float
    b_only: int
    a_only: int


def paired(rows: Sequence[dict[str, Any]], model: str, a: str, b: str) -> Paired | None:
    m = _matrix(rows, model)
    tasks = sorted(t for t, h in m.items() if a in h and b in h)
    if not tasks:
        return None
    d = [m[t][b] - m[t][a] for t in tasks]
    lo, hi = _boot(d)
    return Paired(
        model=model,
        a=a,
        b=b,
        n_tasks=len(tasks),
        diff=sum(d) / len(d),
        lo=lo,
        hi=hi,
        b_only=sum(x > 0 for x in d),
        a_only=sum(x < 0 for x in d),
    )


@dataclass(frozen=True)
class Effect:
    model: str
    factor: str
    n_tasks: int
    effect: float  # mean success at level 1 minus level 0, over the 8-run fraction
    lo: float
    hi: float
    aliases: str


def main_effects(rows: Sequence[dict[str, Any]], model: str) -> list[Effect]:
    """Main effects from the eight fraction runs, using only tasks that have all eight."""
    keys = [c.key for c in fraction()]
    levels = {c.key: c.levels() for c in fraction()}
    m = _matrix(rows, model)
    tasks = sorted(t for t, h in m.items() if all(k in h for k in keys))
    out = []
    for i, name in enumerate(FACTORS):
        hi_keys = [k for k in keys if levels[k][i] == 1]
        lo_keys = [k for k in keys if levels[k][i] == 0]
        per_task = [
            sum(m[t][k] for k in hi_keys) / len(hi_keys)
            - sum(m[t][k] for k in lo_keys) / len(lo_keys)
            for t in tasks
        ]
        lo, hi = _boot(per_task, seed=i)
        eff = sum(per_task) / len(per_task) if per_task else 0.0
        out.append(Effect(model, name, len(tasks), eff, lo, hi, ALIASES[name]))
    return out
