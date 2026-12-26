from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from harnessbench.colab import build_notebook, output_name, package_sources, write_notebook
from harnessbench.tasks import suite_fingerprint

ROOT = Path(__file__).resolve().parents[1]


def _sources_cell(nb: dict) -> str:  # type: ignore[type-arg]
    return next("".join(c["source"]) for c in nb["cells"] if "SOURCES = " in "".join(c["source"]))


def test_notebook_embeds_every_source_file() -> None:
    nb = build_notebook()
    cell = _sources_cell(nb)
    for rel in package_sources():
        assert json.dumps(rel) in cell
    assert "src/harnessbench/tasks/long.py" in package_sources()


def test_notebook_last_cell_names_output_with_schema_fields() -> None:
    nb = build_notebook(["qwen2.5-coder:14b"])
    last = "".join(nb["cells"][-1]["source"])
    assert "output_name(m) for m in MODELS" in last
    assert '["qwen2.5-coder:14b"]' in "".join(nb["cells"][1]["source"])
    assert output_name("qwen2.5-coder:14b") == "results/colab/ollama-qwen2.5-coder-14b.jsonl"
    run = "".join(nb["cells"][-2]["source"])
    assert "--hardware" in run and "--allow-no-sandbox" in run and "results/colab" in run


def test_written_sources_rebuild_the_same_suite(tmp_path: Path) -> None:
    """Execute the notebook's source cell and import the result in a clean interpreter."""
    cell = _sources_cell(build_notebook())
    cell = cell.replace("pathlib.Path('/content/hbench')", f"pathlib.Path({str(tmp_path)!r})")
    exec(compile(cell, "cell", "exec"), {})  # noqa: S102  (our own generated cell)
    out = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-I",
            "-c",
            f"import sys; sys.path.insert(0, {str(tmp_path / 'src')!r}); "
            "from harnessbench.tasks import suite_fingerprint; print(suite_fingerprint())",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == suite_fingerprint()


def test_committed_notebook_is_current(tmp_path: Path) -> None:
    fresh = write_notebook(tmp_path / "nb.ipynb")
    committed = ROOT / "notebooks" / "colab_harness.ipynb"
    assert committed.read_text() == fresh.read_text(), "run scripts/build_colab_notebook.py"
