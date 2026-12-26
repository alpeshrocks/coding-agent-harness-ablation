from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from harnessbench.agent import MAX_STEPS, Agent
from harnessbench.context import BUDGET_CHARS, History, Turn
from harnessbench.harness import FREEHAND, HarnessConfig
from harnessbench.llm import Message, ReplayModel, ScriptedModel
from harnessbench.oracle import replies
from harnessbench.prompts import system_prompt
from harnessbench.sandbox import ALLOWED
from harnessbench.tasks import by_id, dev_tasks, suite


def test_every_task_solvable_and_untouched_fails(tmp_path: Path) -> None:
    for task in suite() + dev_tasks():
        ep = Agent(ReplayModel(replies(task.id)), HarnessConfig()).run(
            task, tmp_path, require_sandbox=False
        )
        assert ep.success, (task.id, ep.reason, ep.transcript)
        empty = Agent(ReplayModel(["DONE"]), HarnessConfig()).run(
            task, tmp_path, require_sandbox=False
        )
        assert not empty.success, task.id


def test_suite_shape() -> None:
    tasks = suite()
    assert len(tasks) == 36 and len({t.id for t in tasks}) == 36
    assert {t.category for t in tasks} == {"shell", "code", "long"}
    assert all(not t.id.startswith("D") for t in tasks)


def test_max_steps(tmp_path: Path) -> None:
    model = ScriptedModel(lambda _: "```bash\nls\n```")
    ep = Agent(model, HarnessConfig()).run(by_id("D01"), tmp_path, require_sandbox=False)
    assert ep.end == "max_steps" and ep.steps == MAX_STEPS and ep.calls == MAX_STEPS


def test_invalid_and_refused_counted(tmp_path: Path) -> None:
    model = ReplayModel(["I think so.\nMaybe.", "```bash\ncurl x\n```", "DONE"])
    ep = Agent(model, HarnessConfig()).run(by_id("D01"), tmp_path, require_sandbox=False)
    assert ep.invalid == 1 and ep.refused == 1 and ep.end == "done"


def test_plan_call_is_pinned(tmp_path: Path) -> None:
    model = ScriptedModel(
        lambda m: "1. look\n2. count" if "numbered plan" in m[-1].content else "DONE"
    )
    ep = Agent(model, HarnessConfig(plan=True)).run(by_id("D01"), tmp_path, require_sandbox=False)
    assert ep.calls == 2 and ep.plan_chars > 0
    assert "Your plan for this task" in model.calls[1][0].content


def test_notes_and_meter_shown(tmp_path: Path) -> None:
    script = ["```bash\necho remember-me > NOTES.md\n```", "```bash\nls\n```", "DONE"]
    model = ScriptedModel(lambda m: script[min(len(model.calls) - 1, 2)])
    ep = Agent(model, FREEHAND).run(by_id("D01"), tmp_path, require_sandbox=False)
    last = model.calls[-1][-1].content
    assert "remember-me" in last and "[usage] 2 of 10 steps used" in last
    assert ep.notes_written


def test_no_notes_or_meter_when_off(tmp_path: Path) -> None:
    model = ScriptedModel(lambda m: "```bash\nls\n```" if len(m) < 4 else "DONE")
    Agent(model, HarnessConfig()).run(by_id("D01"), tmp_path, require_sandbox=False)
    assert all(
        "[usage]" not in msg.content and "NOTES.md" not in msg.content for msg in model.calls[-1]
    )


def _flood(_: Sequence[Message]) -> str:
    return "```bash\nseq 1 5000\n```"


def test_overflow_without_context_management(tmp_path: Path) -> None:
    ep = Agent(ScriptedModel(_flood), HarnessConfig()).run(
        by_id("D01"), tmp_path, require_sandbox=False
    )
    assert ep.end == "overflow" and ep.steps < MAX_STEPS


def test_elision_prevents_overflow(tmp_path: Path) -> None:
    cfg = HarnessConfig(context="elide")
    ep = Agent(ScriptedModel(_flood), cfg).run(by_id("D01"), tmp_path, require_sandbox=False)
    assert ep.end == "max_steps" and ep.elided > 0


def test_summarize_makes_extra_calls(tmp_path: Path) -> None:
    def responder(m: Sequence[Message]) -> str:
        return "summary: ran seq" if "about to be removed" in m[-1].content else _flood(m)

    model = ScriptedModel(responder)
    ep = Agent(model, HarnessConfig(context="summarize", memory=True, meter=True)).run(
        by_id("D01"), tmp_path, require_sandbox=False
    )
    assert ep.end in {"max_steps", "overflow"}
    assert ep.calls >= ep.steps


def test_history_elide_keeps_recent() -> None:
    h = History(system="s", task="t")
    for i in range(5):
        h.turns.append(Turn(f"r{i}", "x" * 3000, f"cmd{i}"))
    n = h.elide(int(BUDGET_CHARS * 0.6))
    assert n >= 1
    assert not h.turns[-1].elided and not h.turns[-2].elided
    assert "elided" in h.messages()[2 * 1 + 1].content


def test_history_summary_replaces_old_turns() -> None:
    h = History(system="s", task="t")
    for i in range(4):
        h.turns.append(Turn(f"r{i}", f"o{i}", f"c{i}"))
    assert "o0" in h.older_text()
    h.apply_summary("did things")
    msgs = h.messages()
    assert "did things" in msgs[1].content and len(msgs) == 2 + 2 * 2


def test_system_prompt_levels() -> None:
    minimal = system_prompt(HarnessConfig(), ALLOWED)
    full = system_prompt(HarnessConfig.from_key("111111"), ALLOWED)
    assert "```bash" in minimal and "Work in this order" not in minimal
    assert "read_file" in full and "Work in this order" in full and "NOTES.md" in full
    assert len(full) > 2 * len(minimal)
