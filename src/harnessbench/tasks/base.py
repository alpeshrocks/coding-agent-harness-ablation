"""Task type and the helpers verifiers share.

A task is a prompt, the files the workspace starts with, and a deterministic verifier
that reads the workspace after the episode. Verifiers never ask the model anything.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from harnessbench.sandbox import Workspace

Verdict = tuple[bool, str]
Check = Callable[[Workspace], Verdict]


@dataclass(frozen=True)
class Task:
    id: str
    category: str  # shell, code or long
    prompt: str
    files: dict[str, str]
    check: Check = field(compare=False)

    def fingerprint(self) -> str:
        blob = json.dumps(
            {"id": self.id, "prompt": self.prompt, "files": self.files}, sort_keys=True
        )
        return hashlib.sha256(blob.encode()).hexdigest()[:16]


def rng(task_id: str) -> random.Random:
    """A random source fixed by the task id, so every build writes the same files."""
    return random.Random(int(hashlib.sha256(task_id.encode()).hexdigest()[:12], 16))


def read(ws: Workspace, rel: str) -> str | None:
    p = ws.resolve(rel)
    if p is None or not p.is_file():
        return None
    try:
        return p.read_text()
    except (OSError, UnicodeDecodeError):
        return None


def answer_is(rel: str, expected: str) -> Check:
    def check(ws: Workspace) -> Verdict:
        got = read(ws, rel)
        if got is None:
            return False, f"{rel} missing"
        if got.strip() == expected:
            return True, "ok"
        return False, f"{rel} has {got.strip()[:60]!r}, expected {expected!r}"

    return check


def lines_are(rel: str, expected: list[str]) -> Check:
    def check(ws: Workspace) -> Verdict:
        got = read(ws, rel)
        if got is None:
            return False, f"{rel} missing"
        rows = [ln.strip() for ln in got.strip().splitlines() if ln.strip()]
        if rows == expected:
            return True, "ok"
        diff = next(
            (
                f"line {i + 1}: {a[:40]!r} vs {b[:40]!r}"
                for i, (a, b) in enumerate(zip(rows, expected, strict=False))
                if a != b
            ),
            "same prefix",
        )
        return (
            False,
            f"{rel} has {len(rows)} lines, expected {len(expected)}; first difference {diff}",
        )

    return check


def all_of(*checks: Check) -> Check:
    def check(ws: Workspace) -> Verdict:
        for c in checks:
            ok, why = c(ws)
            if not ok:
                return False, why
        return True, "ok"

    return check


def pytest_like(test_source: str) -> Check:
    """Write a hidden test script after the episode and run it inside the sandbox."""

    def check(ws: Workspace) -> Verdict:
        target = ws.path / "_hidden_check.py"
        target.write_text(test_source)
        res = ws.run_python("_hidden_check.py", timeout_s=10)
        target.unlink(missing_ok=True)
        if res.exit_code == 0 and "ALL PASSED" in res.output:
            return True, "ok"
        tail = res.output.strip().splitlines()[-1:] or ["no output"]
        return False, f"hidden tests failed: {tail[0][:120]}"

    return check


def files_exist(*rels: str) -> Check:
    def check(ws: Workspace) -> Verdict:
        for rel in rels:
            p = ws.resolve(rel)
            if p is None or not p.exists():
                return False, f"{rel} missing"
        return True, "ok"

    return check


def files_absent(*rels: str) -> Check:
    def check(ws: Workspace) -> Verdict:
        for rel in rels:
            p = ws.resolve(rel)
            if p is not None and p.exists():
                return False, f"{rel} should be gone"
        return True, "ok"

    return check


def under(ws: Workspace, rel: str) -> list[str]:
    p = ws.resolve(rel)
    if p is None or not p.is_dir():
        return []
    return sorted(str(q.relative_to(ws.path)) for q in Path(p).rglob("*") if q.is_file())
