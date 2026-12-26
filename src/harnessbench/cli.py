"""Command line: list the design, run chunks, rebuild the report, replay the demo."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from harnessbench.harness import HarnessConfig, design, label
from harnessbench.runner import Job, Runner, slug
from harnessbench.study import PLAN, configs_for
from harnessbench.tasks import dev_tasks, suite, suite_fingerprint
from harnessbench.tasks.base import Task

ROOT = Path.cwd()


def _jobs(model: str, keys: list[str], task_ids: list[str] | None, dev: bool) -> list[Job]:
    tasks = dev_tasks() if dev else suite()
    if task_ids:
        tasks = [t for t in tasks if t.id in task_ids]
    cfgs = [HarnessConfig.from_key(k) for k in keys]
    return [Job(model, c, t) for t in interleave(tasks) for c in cfgs]


def interleave(tasks: list[Task]) -> list[Task]:
    """Order tasks S01, C01, L01, S02, ... and run every harness on a task before moving on,
    so a run stopped early covers all categories and all harnesses evenly."""
    seen: dict[str, int] = {}
    rank = []
    for t in tasks:
        seen[t.category] = seen.get(t.category, 0) + 1
        rank.append((seen[t.category], t.id))
    order = {tid: i for i, (_, tid) in enumerate(sorted(rank))}
    return sorted(tasks, key=lambda t: order[t.id])


def cmd_run(a: argparse.Namespace) -> int:
    from harnessbench.llm import make_model

    keys = a.harness.split(",") if a.harness else configs_for(a.model)
    tasks = a.tasks.split(",") if a.tasks else None
    jobs = _jobs(a.model, keys, tasks, a.dev)
    name = slug(a.model) + ("-dev" if a.dev else "")
    raw = Path(a.out) / f"{name}.jsonl"
    transcripts = Path(a.out).parent / "transcripts" / f"{name}.jsonl.gz"
    runner = Runner(
        make_model(a.model),
        raw,
        transcripts,
        scratch=Path(a.scratch) if a.scratch else None,
        workers=a.workers,
        hardware=a.hardware or None,
        require_sandbox=not a.allow_no_sandbox,
    )
    stats = runner.run(jobs, max_seconds=a.max_seconds)
    print(json.dumps(stats))
    return 0


def cmd_design(_: argparse.Namespace) -> int:
    print(f"suite fingerprint {suite_fingerprint()}, {len(suite())} tasks")
    for c in design():
        print(c.key, label(c))
    for model, keys in PLAN.items():
        print(f"{model}: {len(keys)} harnesses x {len(suite())} tasks")
    return 0


def cmd_report(a: argparse.Namespace) -> int:
    from harnessbench.report import build_report

    print(build_report(Path(a.root)))
    return 0


def cmd_demo(_: argparse.Namespace) -> int:
    from harnessbench.demo import run_demo

    print(run_demo())
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(prog="hbench")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run one resumable chunk against a local model")
    r.add_argument("--model", required=True, help="ollama:<name> or mlx:<hf repo>")
    r.add_argument("--harness", default="", help="comma-separated harness keys (default: plan)")
    r.add_argument("--tasks", default="", help="comma-separated task ids (default: all)")
    r.add_argument("--dev", action="store_true", help="use the four development tasks")
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--max-seconds", type=float, default=420.0)
    r.add_argument("--out", default="results/raw")
    r.add_argument("--scratch", default="", help="parent directory for agent workspaces")
    r.add_argument("--hardware", default="", help="label stored with each row, e.g. colab-T4")
    r.add_argument(
        "--allow-no-sandbox",
        action="store_true",
        help="run without sandbox-exec; only for a disposable VM such as Colab",
    )
    r.set_defaults(func=cmd_run)
    sub.add_parser("design", help="print the harness design and study plan").set_defaults(
        func=cmd_design
    )
    rep = sub.add_parser("report", help="rebuild results/summary.json, RESULTS.md and README")
    rep.add_argument("--root", default=str(ROOT))
    rep.set_defaults(func=cmd_report)
    sub.add_parser("demo", help="offline replay; calls no model").set_defaults(func=cmd_demo)
    a = ap.parse_args(argv)
    return int(a.func(a))


if __name__ == "__main__":
    raise SystemExit(main())
