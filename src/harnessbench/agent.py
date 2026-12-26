"""One agent loop whose components are switched by a HarnessConfig.

Every harness gets the same step limit, token budget, output cap, sandbox and verifier.
Only the six components differ, so a difference in success can be put down to them.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from harnessbench.actions import Action, parse_bash, parse_tool, run_tool
from harnessbench.context import BUDGET_CHARS, TRIGGER, History, Turn
from harnessbench.harness import HarnessConfig
from harnessbench.llm import ChatModel, Message
from harnessbench.prompts import (
    NOTES_FILE,
    PLAN_REQUEST,
    SUMMARY_REQUEST,
    system_prompt,
    task_message,
)
from harnessbench.sandbox import ALLOWED, Workspace
from harnessbench.tasks.base import Task

MAX_STEPS = 10
TOKEN_BUDGET = 40_000
MAX_OUTPUT = 384
NOTES_CAP = 1500


@dataclass
class Episode:
    task_id: str
    category: str
    success: bool = False
    reason: str = ""
    end: str = ""  # done | max_steps | overflow | budget | model_error
    steps: int = 0
    calls: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    prompt_chars: int = 0
    invalid: int = 0
    refused: int = 0
    elided: int = 0
    summaries: int = 0
    plan_chars: int = 0
    notes_written: bool = False
    wall_s: float = 0.0
    transcript: list[dict[str, str]] = field(default_factory=list)

    @property
    def tokens(self) -> int:
        return self.prompt_tokens + self.output_tokens


class Agent:
    def __init__(self, model: ChatModel, cfg: HarnessConfig, seed: int = 0) -> None:
        self.model = model
        self.cfg = cfg
        self.seed = seed

    def _call(self, ep: Episode, messages: list[Message]) -> str | None:
        res = self.model.complete(messages, max_tokens=MAX_OUTPUT, seed=self.seed)
        ep.calls += 1
        ep.prompt_tokens += res.prompt_tokens
        ep.output_tokens += res.output_tokens
        ep.prompt_chars += sum(len(m.content) for m in messages)
        if res.error:
            ep.end = "model_error"
            ep.reason = res.error
            return None
        return res.text

    def _notes(self, ws: Workspace) -> str:
        p = ws.path / NOTES_FILE
        text = p.read_text(errors="replace")[:NOTES_CAP] if p.is_file() else ""
        return f"[{NOTES_FILE}]\n{text.strip() or '(empty)'}"

    def _meter(self, ep: Episode) -> str:
        return (
            f"[usage] {ep.steps} of {MAX_STEPS} steps used; "
            f"{ep.tokens:,} of {TOKEN_BUDGET:,} tokens used."
        )

    def _act(self, ws: Workspace, action: Action, ep: Episode) -> tuple[str, str]:
        if action.kind == "invalid":
            ep.invalid += 1
            return f"error: {action.error}", "invalid reply"
        if action.kind == "command":
            res = ws.run(action.command)
            if res.refused:
                ep.refused += 1
                return f"refused: {res.refused}", f"`{action.command[:60]}`"
            note = " (timed out after 10 s)" if res.timed_out else ""
            body = res.output.rstrip() or "(no output)"
            return f"exit code {res.exit_code}{note}\n{body}", f"`{action.command[:60]}`"
        return run_tool(ws, action.tool, action.args), f"{action.tool}({_brief(action.args)})"

    def run(
        self, task: Task, scratch: Path | None = None, *, require_sandbox: bool = True
    ) -> Episode:
        ep = Episode(task.id, task.category)
        start = time.monotonic()
        with Workspace(scratch, require_sandbox=require_sandbox) as ws:
            ws.write_files(task.files)
            self._loop(ws, task, ep)
            ok, why = task.check(ws)
            ep.success = ok
            ep.reason = why if not ep.reason else f"{ep.reason}; verifier: {why}"
            ep.notes_written = (ws.path / NOTES_FILE).is_file()
        ep.wall_s = round(time.monotonic() - start, 2)
        return ep

    def _loop(self, ws: Workspace, task: Task, ep: Episode) -> None:
        cfg = self.cfg
        system = system_prompt(cfg, ALLOWED)
        hist = History(system=system, task=task_message(task.prompt))
        if cfg.plan:
            msgs = [Message("system", system), Message("user", f"{hist.task}\n\n{PLAN_REQUEST}")]
            plan = self._call(ep, msgs)
            if plan is None:
                return
            plan = plan.strip()[:1500]
            ep.plan_chars = len(plan)
            ep.transcript.append({"role": "plan", "text": plan})
            hist.system = f"{system}\n\nYour plan for this task:\n{plan}"
        parse = parse_tool if cfg.actions == "tools" else parse_bash
        while ep.steps < MAX_STEPS:
            if ep.tokens >= TOKEN_BUDGET:
                ep.end = "budget"
                return
            header = self._notes(ws) if cfg.memory else ""
            footer = self._meter(ep) if cfg.meter else ""
            if not self._manage(hist, ep, header, footer):
                return
            reply = self._call(ep, hist.messages(footer, header))
            if reply is None:
                return
            ep.steps += 1
            action = parse(reply)
            ep.transcript.append({"role": "assistant", "text": reply[:2000]})
            if action.kind == "finish":
                ep.end = "done"
                return
            obs, label = self._act(ws, action, ep)
            ep.transcript.append({"role": "observation", "text": obs[:1500]})
            hist.turns.append(Turn(reply, obs, label))
            if action.finish_after:
                ep.end = "done"
                return
        ep.end = "max_steps"

    def _manage(self, hist: History, ep: Episode, header: str, footer: str) -> bool:
        """Apply the context policy; return False when the episode must end on overflow."""
        limit = int(BUDGET_CHARS * TRIGGER)
        if self.cfg.context != "none" and hist.size(footer, header) > limit:
            ep.elided += hist.elide(limit)
            if self.cfg.context == "summarize" and hist.size(footer, header) > limit:
                old = hist.older_text()
                if old:
                    msgs = [
                        Message("system", hist.system),
                        Message(
                            "user",
                            f"{hist.task}\n\nYour earlier steps:\n{old}\n\n{SUMMARY_REQUEST}",
                        ),
                    ]
                    text = self._call(ep, msgs)
                    if text is None:
                        return False
                    hist.apply_summary(text.strip()[:1500])
                    ep.summaries += 1
                    ep.transcript.append({"role": "summary", "text": text[:1500]})
        if hist.size(footer, header) > BUDGET_CHARS:
            ep.end = "overflow"
            return False
        return True


def _brief(args: dict[str, Any]) -> str:
    parts = []
    for k, v in args.items():
        s = str(v)
        parts.append(f"{k}={s[:30]!r}" if len(s) > 30 else f"{k}={s!r}")
    return ", ".join(parts)[:80]
