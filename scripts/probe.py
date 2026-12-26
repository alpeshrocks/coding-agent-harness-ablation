"""Calibration probe on the four development tasks (never the frozen suite).

Measures, for one model: whether Ollama's prompt_eval_count counts cached prefix tokens,
and how many episodes finish per minute with 1 and with 4 concurrent workers. Writes
results/probe/<model>.json. The numbers sized the study plan; they are not study results.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from harnessbench.harness import HarnessConfig
from harnessbench.llm import Message, OllamaModel
from harnessbench.runner import Job, Runner, slug
from harnessbench.tasks import dev_tasks

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama3.2:latest")
    ap.add_argument("--scratch", default="")
    a = ap.parse_args()
    model = OllamaModel(a.model)
    out: dict[str, object] = {"model": a.model, "loadavg_start": os.getloadavg()}
    long_msg = [Message("user", "Repeat the word ok. " + "filler text " * 400)]
    first = model.complete(long_msg, max_tokens=4, seed=0)
    second = model.complete(long_msg, max_tokens=4, seed=0)
    out["cache_check"] = {
        "first_prompt_tokens": first.prompt_tokens,
        "second_prompt_tokens": second.prompt_tokens,
    }
    scratch = Path(a.scratch) if a.scratch else None
    cfgs = [HarnessConfig.from_key("000000"), HarnessConfig.from_key("111111")]
    for workers in (1, 4):
        raw = ROOT / "results" / "probe" / f"{slug(a.model)}-w{workers}.jsonl"
        raw.unlink(missing_ok=True)
        jobs = [Job(a.model, c, t) for t in dev_tasks() for c in cfgs]
        t0 = time.monotonic()
        stats = Runner(model, raw, scratch=scratch, workers=workers).run(jobs, max_seconds=600)
        out[f"workers_{workers}"] = {**stats, "wall_s": round(time.monotonic() - t0, 1)}
        print(json.dumps(out), flush=True)
    out["loadavg_end"] = os.getloadavg()
    path = ROOT / "results" / "probe" / f"{slug(a.model)}.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
