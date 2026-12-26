"""Conversation state and the three context policies.

The budget is counted in characters, not tokens, so that every model gets the same amount
of history whatever its tokenizer. The server is given a context window large enough that
it never truncates silently below this budget.

none       every message is kept; when the prompt passes the budget the episode ends with
           a context overflow, which is what a harness without management does in practice
elide      past 60% of the budget, old command outputs are replaced by one-line stubs,
           oldest first, always keeping the last two outputs intact
summarize  elide first; if still past 60%, the model writes a summary of the older steps,
           which replaces them (one extra call, counted in tokens)
"""

from __future__ import annotations

from dataclasses import dataclass, field

from harnessbench.llm import Message

BUDGET_CHARS = 12_000
TRIGGER = 0.6
KEEP_RECENT = 2


@dataclass
class Turn:
    reply: str
    observation: str
    label: str
    elided: bool = False


@dataclass
class History:
    system: str
    task: str
    turns: list[Turn] = field(default_factory=list)
    summary: str = ""
    summarized_upto: int = 0

    def messages(self, footer: str = "", header: str = "") -> list[Message]:
        msgs = [Message("system", self.system)]
        live = self.turns[self.summarized_upto :]
        first = self.task
        if self.summary:
            first += f"\n\nSummary of your earlier steps:\n{self.summary}"
        if not live:
            msgs.append(Message("user", _wrap(first, header, footer)))
            return msgs
        msgs.append(Message("user", first))
        for i, t in enumerate(live):
            msgs.append(Message("assistant", t.reply))
            obs = _stub(t) if t.elided else t.observation
            if i == len(live) - 1:
                obs = _wrap(obs, header, footer)
            msgs.append(Message("user", obs))
        return msgs

    def size(self, footer: str = "", header: str = "") -> int:
        return sum(len(m.content) for m in self.messages(footer, header))

    def elide(self, limit: int) -> int:
        """Stub out old observations until the prompt fits under `limit`; return how many."""
        n = 0
        live = self.turns[self.summarized_upto :]
        for t in live[: max(0, len(live) - KEEP_RECENT)]:
            if self.size() <= limit:
                break
            if not t.elided and len(t.observation) > len(_stub(t)):
                t.elided = True
                n += 1
        return n

    def older_text(self) -> str:
        live = self.turns[self.summarized_upto :]
        old = live[: max(0, len(live) - KEEP_RECENT)]
        return "\n\n".join(f"Action: {t.reply}\nResult: {t.observation[:800]}" for t in old)

    def apply_summary(self, text: str) -> None:
        live_count = len(self.turns) - self.summarized_upto
        self.summarized_upto += max(0, live_count - KEEP_RECENT)
        self.summary = (self.summary + "\n" + text).strip()[-3000:]


def _stub(t: Turn) -> str:
    lines = t.observation.count("\n") + 1
    return f"[output of {t.label} elided to save space: {lines} lines]"


def _wrap(body: str, header: str, footer: str) -> str:
    out = body
    if header:
        out = f"{header}\n\n{out}"
    if footer:
        out = f"{out}\n\n{footer}"
    return out
