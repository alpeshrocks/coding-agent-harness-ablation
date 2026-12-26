from __future__ import annotations

import gzip
import json
import shutil
from pathlib import Path

from harnessbench.demo import run_demo
from harnessbench.harness import PRESCRIPTIVE, HarnessConfig, design
from harnessbench.llm import ScriptedModel
from harnessbench.oracle import SOLUTIONS
from harnessbench.report import BEGIN, END, build_report
from harnessbench.runner import Job, Runner, load_rows, slug
from harnessbench.tasks import by_id, suite

ORACLE_BY_TASK = {t: [f"```bash\n{c}\n```" for c in cmds] for t, cmds in SOLUTIONS.items()}


def oracle_model() -> ScriptedModel:
    """Solves a task from its prompt text; enough to fill raw rows without a real model."""
    prompts = {t.prompt: t.id for t in suite()}

    def respond(messages):  # type: ignore[no-untyped-def]
        task_id = next(prompts[p] for p in prompts if p in messages[1].content)
        done = sum(1 for m in messages if m.role == "assistant")
        steps = ORACLE_BY_TASK[task_id]
        return steps[done] if done < len(steps) else "DONE"

    return ScriptedModel(respond)


def _runner(tmp_path: Path, workers: int = 1, clock=None) -> Runner:  # type: ignore[no-untyped-def]
    kw = {"clock": clock} if clock else {}
    return Runner(
        oracle_model(),
        tmp_path / "results" / "raw" / "m.jsonl",
        tmp_path / "results" / "transcripts" / "m.jsonl.gz",
        scratch=tmp_path,
        workers=workers,
        require_sandbox=False,
        **kw,
    )


def test_runner_resumes_and_skips_done(tmp_path: Path) -> None:
    jobs = [Job("m", HarnessConfig(), by_id(t)) for t in ("S01", "S03", "C01")]
    r = _runner(tmp_path, workers=2)
    assert r.run(jobs[:2])["ran"] == 2
    stats = r.run(jobs)
    assert stats == {"ran": 1, "left": 0, "seconds": stats["seconds"]}
    rows = load_rows(tmp_path / "results" / "raw" / "m.jsonl")
    assert len(rows) == 3 and all(row["success"] for row in rows)
    with gzip.open(tmp_path / "results" / "transcripts" / "m.jsonl.gz", "rt") as g:
        assert len(g.read().splitlines()) == 3


def test_runner_stops_starting_after_deadline(tmp_path: Path) -> None:
    ticks = iter(range(0, 10_000, 100))
    jobs = [Job("m", HarnessConfig(), by_id(t)) for t in ("S01", "S03", "C01")]
    stats = _runner(tmp_path, clock=lambda: float(next(ticks))).run(jobs, max_seconds=150)
    assert stats["ran"] < 3 and stats["left"] == 3 - stats["ran"]


def test_load_rows_skips_damage(tmp_path: Path) -> None:
    p = tmp_path / "x.jsonl"
    p.write_text('{"a": 1}\n{broken\n\n{"a": 2}\n')
    assert load_rows(p) == [{"a": 1}, {"a": 2}]


def test_slug() -> None:
    assert slug("mlx:mlx-community/Qwen2.5-0.5B-Instruct-4bit") == "qwen2.5-0.5b-instruct-4bit"
    assert slug("ollama:llama3.2:latest") == "ollama-llama3.2-latest"


def _project(tmp_path: Path) -> Path:
    (tmp_path / "README.md").write_text(f"# x\n\n{BEGIN}\nSTALE-TABLE\n{END}\n\nrest\n")
    return tmp_path


def test_report_partial_run(tmp_path: Path) -> None:
    root = _project(tmp_path)
    jobs = [Job("ollama:llama3.2:latest", c, by_id("S01")) for c in design()]
    runner = Runner(
        oracle_model(),
        root / "results" / "raw" / "a.jsonl",
        scratch=tmp_path,
        require_sandbox=False,
    )
    runner.run(jobs)
    build_report(root)
    readme = (root / "README.md").read_text()
    assert (
        "partial" in readme and "1/1" in readme and "rest" in readme and "STALE-TABLE" not in readme
    )
    results = (root / "results" / "RESULTS.md").read_text()
    assert "## Colab GPU models\n\nNot yet run." in results
    summary = json.loads((root / "results" / "summary.json").read_text())
    assert summary["colab"]["cells"] == [] and len(summary["local"]["cells"]) == 11


def test_report_complete_run_and_colab(tmp_path: Path) -> None:
    root = _project(tmp_path)
    raw = root / "results" / "raw" / "a.jsonl"
    template = None
    rows = []
    jobs = [Job("ollama:llama3.2:latest", PRESCRIPTIVE, by_id("S01"))]
    Runner(oracle_model(), raw, scratch=tmp_path, require_sandbox=False).run(jobs)
    template = load_rows(raw)[0]
    for c in design():
        for t in suite():
            rows.append(
                template
                | {
                    "harness": c.key,
                    "config": c.as_dict(),
                    "task": t.id,
                    "category": t.category,
                    "success": t.id < "L",
                }
            )
    raw.write_text("".join(json.dumps(r) + "\n" for r in rows))
    colab = root / "results" / "colab"
    colab.mkdir(parents=True)
    crow = template | {"model": "colab:Qwen/Qwen2.5-Coder-14B-Instruct", "hardware": "colab-T4"}
    (colab / "c.jsonl").write_text(json.dumps(crow) + "\n")
    build_report(root)
    readme = (root / "README.md").read_text()
    assert "72 of 72 planned episodes (complete)" in readme
    assert "12/36" in readme and "36 tasks" in readme
    results = (root / "results" / "RESULTS.md").read_text()
    assert "colab-T4" in results and "Not yet run." not in results
    assert "1 of 396 planned episodes (partial)" in results


def test_report_ignores_other_suites_and_dev_rows(tmp_path: Path) -> None:
    root = _project(tmp_path)
    raw = root / "results" / "raw"
    raw.mkdir(parents=True)
    (raw / "x.jsonl").write_text(json.dumps({"suite": "old", "task": "S01"}) + "\n")
    assert build_report(root).startswith("0 local rows")


def test_demo_runs_offline(tmp_path: Path) -> None:
    out = run_demo(tmp_path)
    assert out.count("success=True") == 3 and "success=False" in out
    assert "No recorded real episodes" in out


def test_demo_shows_recorded_episode(tmp_path: Path) -> None:
    t = tmp_path / "results" / "transcripts"
    t.mkdir(parents=True)
    rec = {
        "model": "m",
        "harness": "000000",
        "task": "S04",
        "seed": 0,
        "transcript": [{"role": "assistant", "text": "```bash\nls\n```"}],
    }
    with gzip.open(t / "m.jsonl.gz", "wt") as g:
        g.write(json.dumps(rec) + "\n")
    assert "Recorded real episode" in run_demo(tmp_path)
    shutil.rmtree(t)


def test_interleave_spreads_categories() -> None:
    from harnessbench.cli import interleave

    order = [t.category for t in interleave(suite())]
    assert len(order) == 36
    for i in range(0, 36, 3):
        assert sorted(order[i : i + 3]) == ["code", "long", "shell"]


def test_transcripts_hide_account_name() -> None:
    import getpass

    from harnessbench.runner import _redact

    out = _redact([{"role": "observation", "text": f"drwxr-xr-x 3 {getpass.getuser()} staff"}])
    assert getpass.getuser() not in out[0]["text"] and "<user>" in out[0]["text"]
