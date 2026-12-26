"""Resumable runs: one raw row per (model, harness, task) appended as each episode ends.

A chunk stops starting new episodes after `max_seconds`, so it fits under the machine-wide
queue's time limit. Rows already on disk are skipped, so a chunk can be killed and rerun.
"""

from __future__ import annotations

import getpass
import gzip
import json
import logging
import os
import platform
import re
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from harnessbench import __version__
from harnessbench.agent import Agent, Episode
from harnessbench.harness import HarnessConfig
from harnessbench.llm import ChatModel
from harnessbench.tasks import suite_fingerprint
from harnessbench.tasks.base import Task

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Job:
    model: str
    cfg: HarnessConfig
    task: Task
    seed: int = 0

    @property
    def key(self) -> tuple[str, str, str, int]:
        return (self.model, self.cfg.key, self.task.id, self.seed)


def _redact(transcript: list[dict[str, str]]) -> list[dict[str, str]]:
    """Hide the local account name (it shows up in `ls -l` output) in stored transcripts."""
    user = getpass.getuser()
    return [{k: v.replace(user, "<user>") for k, v in item.items()} for item in transcript]


def slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "-", model.split("/")[-1]).strip("-").lower()


def load_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                rows.append(json.loads(line))
            except ValueError:
                log.warning("skipping a damaged row in %s", path)
    return rows


def done_keys(rows: Iterable[dict[str, Any]]) -> set[tuple[str, str, str, int]]:
    return {(r["model"], r["harness"], r["task"], int(r.get("seed", 0))) for r in rows}


def row_from(job: Job, ep: Episode, hardware: str) -> dict[str, Any]:
    return {
        "model": job.model,
        "harness": job.cfg.key,
        "config": job.cfg.as_dict(),
        "task": job.task.id,
        "category": job.task.category,
        "seed": job.seed,
        "success": ep.success,
        "reason": ep.reason[:200],
        "end": ep.end,
        "steps": ep.steps,
        "calls": ep.calls,
        "prompt_tokens": ep.prompt_tokens,
        "output_tokens": ep.output_tokens,
        "prompt_chars": ep.prompt_chars,
        "invalid": ep.invalid,
        "refused": ep.refused,
        "elided": ep.elided,
        "summaries": ep.summaries,
        "plan_chars": ep.plan_chars,
        "notes_written": ep.notes_written,
        "wall_s": ep.wall_s,
        "loadavg_1m": round(os.getloadavg()[0], 2),
        "hardware": hardware,
        "suite": suite_fingerprint(),
        "version": __version__,
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def default_hardware() -> str:
    return f"local-{platform.machine()}-shared"


class Runner:
    def __init__(
        self,
        model: ChatModel,
        raw_path: Path,
        transcript_path: Path | None = None,
        *,
        scratch: Path | None = None,
        workers: int = 1,
        hardware: str | None = None,
        require_sandbox: bool = True,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.model = model
        self.raw_path = raw_path
        self.transcript_path = transcript_path
        self.scratch = scratch
        self.workers = workers
        self.hardware = hardware or default_hardware()
        self.require_sandbox = require_sandbox
        self.clock = clock
        self._lock = threading.Lock()

    def pending(self, jobs: list[Job]) -> list[Job]:
        done = done_keys(load_rows(self.raw_path))
        return [j for j in jobs if j.key not in done]

    def _one(self, job: Job) -> dict[str, Any]:
        agent = Agent(self.model, job.cfg, seed=job.seed)
        ep = agent.run(job.task, self.scratch, require_sandbox=self.require_sandbox)
        row = row_from(job, ep, self.hardware)
        with self._lock:
            self.raw_path.parent.mkdir(parents=True, exist_ok=True)
            with self.raw_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
            if self.transcript_path is not None:
                self.transcript_path.parent.mkdir(parents=True, exist_ok=True)
                rec: dict[str, Any] = {
                    "model": job.model,
                    "harness": job.cfg.key,
                    "task": job.task.id,
                    "seed": job.seed,
                    "transcript": _redact(ep.transcript),
                }
                with gzip.open(self.transcript_path, "at") as g:
                    g.write(json.dumps(rec) + "\n")
        return row

    def run(self, jobs: list[Job], max_seconds: float = 420.0) -> dict[str, int]:
        todo = self.pending(jobs)
        start = self.clock()
        finished = 0
        it = iter(todo)
        running: set[Future[dict[str, Any]]] = set()
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            while True:
                while len(running) < self.workers and self.clock() - start < max_seconds:
                    job = next(it, None)
                    if job is None:
                        break
                    running.add(pool.submit(self._one, job))
                if not running:
                    break
                done, running = wait(running, return_when=FIRST_COMPLETED)
                for fut in done:
                    fut.result()
                    finished += 1
        left = len(self.pending(jobs))
        return {"ran": finished, "left": left, "seconds": int(self.clock() - start)}
