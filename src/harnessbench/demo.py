"""Offline demo: scripted episodes through two harnesses, then one recorded real episode.

No model is called. The scripted replies are the reference solutions in oracle.py, so the
demo shows the loop, the sandbox and the verifiers working, not how good any model is.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from harnessbench.agent import Agent, Episode
from harnessbench.harness import BASH_MINIMAL, FREEHAND, HarnessConfig, label
from harnessbench.llm import ReplayModel
from harnessbench.oracle import replies
from harnessbench.tasks import by_id

TYPED_S04 = [
    '```json\n{"tool": "read_file", "args": {"path": "sales.csv", "end": 3}}\n```',
    '```json\n{"tool": "write_file", "args": {"path": "sum.py", "content": '
    "\"import csv\\nrows = csv.DictReader(open('sales.csv'))\\n"
    "open('answer.txt', 'w').write(str(sum(int(r['amount']) for r in rows)))\\n\"}}\n```",
    '```json\n{"tool": "run_python", "args": {"path": "sum.py"}}\n```',
    '```json\n{"tool": "finish", "args": {}}\n```',
]


def _show(title: str, ep: Episode) -> list[str]:
    out = [f"== {title}"]
    for item in ep.transcript:
        text = item["text"].strip().replace("\n", "\n   ")
        out.append(f"[{item['role']}] {text[:400]}")
    out.append(
        f"-> success={ep.success} ({ep.reason}); end={ep.end}; steps={ep.steps}; "
        f"calls={ep.calls}; words in prompts={ep.prompt_tokens}"
    )
    return [*out, ""]


def _recorded(root: Path) -> list[str]:
    files = sorted((root / "results" / "transcripts").glob("*.jsonl.gz"))
    for f in files:
        with gzip.open(f, "rt") as g:
            for line in g:
                rec = json.loads(line)
                if rec["harness"] == BASH_MINIMAL.key and rec["task"] == "S04":
                    out = [
                        f"== Recorded real episode: {rec['model']}, harness {rec['harness']}, S04"
                    ]
                    for item in rec["transcript"][:8]:
                        text = item["text"].strip().replace("\n", "\n   ")
                        out.append(f"[{item['role']}] {text[:300]}")
                    return out
    return ["== No recorded real episodes yet (results/transcripts is empty)."]


def run_demo(root: Path | None = None) -> str:
    root = root or Path.cwd()
    lines: list[str] = []
    s01 = by_id("S01")
    ep = Agent(ReplayModel(replies("S01")), BASH_MINIMAL).run(s01, require_sandbox=False)
    lines += _show(f"S01 with {label(BASH_MINIMAL)}", ep)
    notes = ["```bash\necho 'S04: sum amount column' > NOTES.md\n```", *replies("S04")]
    ep = Agent(ReplayModel(notes), FREEHAND).run(by_id("S04"), require_sandbox=False)
    lines += _show(f"S04 with {label(FREEHAND)}", ep)
    typed = HarnessConfig(actions="tools")
    ep = Agent(ReplayModel(TYPED_S04), typed).run(by_id("S04"), require_sandbox=False)
    lines += _show("S04 with typed tools", ep)
    wrong = ["```bash\necho 7 > answer.txt\n```", "DONE"]
    ep = Agent(ReplayModel(wrong), BASH_MINIMAL).run(s01, require_sandbox=False)
    lines += _show("S01 with a wrong answer (the verifier rejects it)", ep)
    lines += _recorded(root)
    return "\n".join(lines)
