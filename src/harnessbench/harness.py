"""Harness configurations and the fractional factorial design over them.

Six components, each with a "less scaffolding" level (0) and a "more" level (1):

    A prompt    minimal                 procedural workflow and rules
    B actions   one bash command        typed tools (read, write, replace, grep, run_python)
    C plan      none                    a forced planning call, pinned in context
    D context   none (overflow ends)    rule-based elision of old outputs
    E memory    none                    a notes file shown every turn
    F meter     hidden                  step and token usage shown every turn

The full factorial has 64 cells, too many for this Mac. The study uses the 2^(6-3)
resolution III fraction with generators D = AB, E = AC, F = BC: 8 configurations in which
every main effect is estimable but each is aliased with two-factor interactions. The
fraction contains the everything-on harness. Anchors outside the fraction are run on top:
the everything-off bash loop, a Freehand-style harness (bash, minimal prompt, memory and
meter only), and everything-on with staged summarization in place of elision.
"""

from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass

FACTORS = ("prompt", "actions", "plan", "context", "memory", "meter")
LETTERS = "ABCDEF"


@dataclass(frozen=True)
class HarnessConfig:
    prompt: str = "minimal"  # minimal | procedural
    actions: str = "bash"  # bash | tools
    plan: bool = False
    context: str = "none"  # none | elide | summarize
    memory: bool = False
    meter: bool = False

    def levels(self) -> tuple[int, ...]:
        return (
            int(self.prompt == "procedural"),
            int(self.actions == "tools"),
            int(self.plan),
            int(self.context != "none"),
            int(self.memory),
            int(self.meter),
        )

    @property
    def key(self) -> str:
        """Short stable name: one digit per factor, with s marking summarization."""
        digits = "".join(str(x) for x in self.levels())
        return digits[:3] + ("s" if self.context == "summarize" else digits[3]) + digits[4:]

    def as_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_levels(cls, lv: tuple[int, ...], *, summarize: bool = False) -> HarnessConfig:
        a, b, c, d, e, f = lv
        return cls(
            prompt="procedural" if a else "minimal",
            actions="tools" if b else "bash",
            plan=bool(c),
            context=("summarize" if summarize else "elide") if d else "none",
            memory=bool(e),
            meter=bool(f),
        )

    @classmethod
    def from_key(cls, key: str) -> HarnessConfig:
        if len(key) != 6 or any(ch not in "01s" for ch in key) or "s" in key[:3] + key[4:]:
            raise ValueError(f"bad harness key {key!r}")
        lv = tuple(1 if ch in "1s" else 0 for ch in key)
        return cls.from_levels(lv, summarize=key[3] == "s")


def fraction() -> list[HarnessConfig]:
    """The eight runs of the 2^(6-3) design, D = AB, E = AC, F = BC (in +1/-1 coding)."""
    out = []
    for a, b, c in itertools.product((0, 1), repeat=3):

        def prod(x: int, y: int) -> int:
            return int((1 if x else -1) * (1 if y else -1) > 0)

        out.append(HarnessConfig.from_levels((a, b, c, prod(a, b), prod(a, c), prod(b, c))))
    return out


BASH_MINIMAL = HarnessConfig()
FREEHAND = HarnessConfig(memory=True, meter=True)
PRESCRIPTIVE = HarnessConfig.from_levels((1, 1, 1, 1, 1, 1))
PRESCRIPTIVE_SUMMARIZE = HarnessConfig.from_levels((1, 1, 1, 1, 1, 1), summarize=True)

NAMES = {
    BASH_MINIMAL.key: "bash-only minimal (baseline)",
    FREEHAND.key: "Freehand-style: bash, notes, meter",
    PRESCRIPTIVE.key: "most prescriptive (baseline)",
    PRESCRIPTIVE_SUMMARIZE.key: "most prescriptive, summarization",
}


def anchors() -> list[HarnessConfig]:
    return [BASH_MINIMAL, FREEHAND, PRESCRIPTIVE_SUMMARIZE]


def design() -> list[HarnessConfig]:
    return fraction() + anchors()


def label(cfg: HarnessConfig) -> str:
    if cfg.key in NAMES:
        return NAMES[cfg.key]
    on = [name for name, lv in zip(FACTORS, cfg.levels(), strict=True) if lv]
    return "+".join(on) if on else "none"
