"""Run the study for one model in chunks through the machine-wide heavy queue.

Each chunk is one `hbench run` call that stops starting episodes after --chunk-seconds, so
it fits under the queue's 8-minute limit. Raw rows are appended as episodes end, so this
script can be stopped and restarted at any point without redoing finished episodes.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QUEUE = ROOT.parent / "build-queue" / "heavy.py"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="ollama:<name> or mlx:<hf repo>")
    ap.add_argument("--harness", default="")
    ap.add_argument("--tasks", default="")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--chunk-seconds", type=int, default=330)
    ap.add_argument("--max-chunks", type=int, default=1)
    ap.add_argument("--scratch", default=os.environ.get("HBENCH_SCRATCH", ""))
    ap.add_argument("--queue", default=os.environ.get("HEAVY_QUEUE", str(DEFAULT_QUEUE)))
    a = ap.parse_args()
    uv = ["uv", "run", "--extra", "mlx"] if a.model.startswith("mlx:") else ["uv", "run"]
    run = [*uv, "hbench", "run", "--model", a.model, "--workers", str(a.workers)]
    run += ["--max-seconds", str(a.chunk_seconds)]
    for flag, value in (("--harness", a.harness), ("--tasks", a.tasks), ("--scratch", a.scratch)):
        if value:
            run += [flag, value]
    queue = Path(a.queue)
    for chunk in range(a.max_chunks):
        cmd = run
        if queue.exists():
            cmd = [
                sys.executable,
                str(queue),
                "--name",
                ROOT.name,
                "--max-minutes",
                "8",
                "--",
                *run,
            ]
        out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)  # noqa: S603
        lines = [ln for ln in out.stdout.splitlines() if ln.startswith("{")]
        if not lines:
            print(out.stdout + out.stderr, file=sys.stderr)
            return out.returncode or 1
        stats = json.loads(lines[-1])
        print(f"chunk {chunk + 1}: {stats}", flush=True)
        if stats["left"] == 0:
            return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
