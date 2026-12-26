"""Which models and harnesses the study runs.

The full plan is every harness of the design on every model. The heavy-queue budget for
this build (60 minutes, of which the probe used 8) cannot cover it: the probe measured
about 28 seconds per episode for the 3B model with one worker, and Ollama on this Mac gained
nothing from concurrent requests. So the local runs follow a priority order fixed before
any suite run, and the Colab notebook carries the full plan.

The first suite chunk ran 8 episodes in 347 seconds (about 43 seconds each), slower than
the probe. The Freehand-style harness was then dropped from the local plan for the 3B
model so that the two baselines could finish on all 36 tasks; the two Freehand episodes
already run stay in the raw rows. Both baselines then finished on all 36 tasks, and one
last chunk ran the Freehand-style harness on 8 more tasks (10 in all).
"""

from __future__ import annotations

from dataclasses import dataclass

from harnessbench.harness import BASH_MINIMAL, PRESCRIPTIVE, design


@dataclass(frozen=True)
class ModelInfo:
    spec: str
    label: str
    billions: float


MODELS = [
    ModelInfo(
        "mlx:mlx-community/Qwen2.5-0.5B-Instruct-4bit", "Qwen2.5 0.5B Instruct, MLX 4-bit", 0.5
    ),
    ModelInfo(
        "mlx:mlx-community/Qwen2.5-1.5B-Instruct-4bit", "Qwen2.5 1.5B Instruct, MLX 4-bit", 1.5
    ),
    ModelInfo("ollama:llama3.2:latest", "Llama 3.2 3B, Ollama Q4", 3.0),
    ModelInfo("ollama:qwen2.5-coder:latest", "Qwen2.5-Coder 7B, Ollama Q4", 7.0),
    ModelInfo("ollama:qwen2.5:0.5b", "Qwen2.5 0.5B Instruct, Ollama Q4", 0.5),
    ModelInfo("ollama:qwen2.5:1.5b", "Qwen2.5 1.5B Instruct, Ollama Q4", 1.5),
    ModelInfo("ollama:llama3.2:3b", "Llama 3.2 3B, Ollama Q4", 3.0),
    ModelInfo("ollama:qwen2.5-coder:7b", "Qwen2.5-Coder 7B, Ollama Q4", 7.0),
    ModelInfo("ollama:qwen2.5-coder:14b", "Qwen2.5-Coder 14B, Ollama Q4", 14.0),
]

ALL = [c.key for c in design()]
BASELINES = [BASH_MINIMAL.key, PRESCRIPTIVE.key]

# Local priority order: each entry runs to completion before the next starts.
LOCAL_PRIORITY: list[tuple[str, list[str]]] = [
    ("ollama:llama3.2:latest", BASELINES),
    ("mlx:mlx-community/Qwen2.5-1.5B-Instruct-4bit", BASELINES),
    ("mlx:mlx-community/Qwen2.5-0.5B-Instruct-4bit", BASELINES),
    ("ollama:qwen2.5-coder:latest", BASELINES),
]

PLAN: dict[str, list[str]] = dict(LOCAL_PRIORITY)


def configs_for(model: str) -> list[str]:
    return PLAN.get(model, ALL)


def planned_episodes(model: str, n_tasks: int) -> int:
    return len(configs_for(model)) * n_tasks


def model_label(spec: str) -> str:
    for m in MODELS:
        if m.spec == spec:
            return m.label
    return spec.split(":", 1)[-1]


def model_order(spec: str) -> float:
    for m in MODELS:
        if m.spec == spec:
            return m.billions
    return 1000.0
