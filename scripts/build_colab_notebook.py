"""Regenerate notebooks/colab_harness.ipynb from the current source in src/."""

from __future__ import annotations

import argparse
from pathlib import Path

from harnessbench.colab import DEFAULT_MODELS, write_notebook

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--out", default=str(ROOT / "notebooks" / "colab_harness.ipynb"))
    a = ap.parse_args()
    print(write_notebook(Path(a.out), a.models.split(",")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
