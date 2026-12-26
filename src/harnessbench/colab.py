"""Build a self-contained Colab notebook that runs the same study on larger models.

The repository is not published, so the notebook carries the package source inline and
writes it to disk before running. It installs Ollama on the Colab VM and pulls each model of
the ladder (0.5B to 14B) in the same Q4 format as the local runs, so the models differ in
size and not in serving stack. Rows have the local schema plus "hardware": "colab-<gpu>".
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PACKAGE = Path(__file__).resolve().parent
DEFAULT_MODELS = [
    "qwen2.5:0.5b",
    "qwen2.5:1.5b",
    "llama3.2:3b",
    "qwen2.5-coder:7b",
    "qwen2.5-coder:14b",
]


def package_sources(root: Path = PACKAGE) -> dict[str, str]:
    """Every .py file of the package, keyed by its path under src/."""
    out = {}
    for p in sorted(root.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        out[f"src/harnessbench/{p.relative_to(root).as_posix()}"] = p.read_text()
    return out


def _cell(kind: str, source: str) -> dict[str, Any]:
    cell: dict[str, Any] = {"cell_type": kind, "metadata": {}, "source": source.splitlines(True)}
    if kind == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    return cell


def output_name(model: str) -> str:
    from harnessbench.runner import slug

    return f"results/colab/{slug('ollama:' + model)}.jsonl"


def build_notebook(models: list[str] | None = None, workers: int = 4) -> dict[str, Any]:
    models = models or DEFAULT_MODELS
    sources = package_sources()
    cells = [
        _cell(
            "markdown",
            "# Harness components across a model ladder\n\n"
            "Runs all 11 harnesses on the 36 frozen tasks for each model in `MODELS`, served by "
            "Ollama on the Colab GPU in the same Q4 format as the local runs. The source is "
            "written to disk by the notebook itself. Agent commands run in temporary "
            "directories with the same allowlist and timeouts as on the Mac; macOS "
            "sandbox-exec is not available here, which is acceptable only because the Colab "
            "VM is disposable.\n\n"
            "Run every cell in order. Rows are appended as episodes end, so rerunning the run "
            "cell continues where it stopped. The last cell names the output files.",
        ),
        _cell("code", f"MODELS = {json.dumps(models)}\nWORKERS = {workers}"),
        _cell(
            "code",
            "import subprocess\n"
            "gpu = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],\n"
            "                     capture_output=True, text=True).stdout.strip().split('\\n')[0]\n"
            "HARDWARE = 'colab-' + (gpu.replace('NVIDIA ', '').replace(' ', '-') or 'cpu')\n"
            "print(HARDWARE)",
        ),
        _cell(
            "code",
            "!apt-get -qq install -y zstd > /dev/null\n"
            "!curl -fsSL https://ollama.com/install.sh | sh\n"
            "import os, time\n"
            "env = dict(os.environ, OLLAMA_NUM_PARALLEL=str(WORKERS), OLLAMA_HOST='127.0.0.1:11434')\n"
            "server = subprocess.Popen(['ollama', 'serve'], env=env,\n"
            "                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
            "time.sleep(5)\n"
            "!pip -q install httpx",
        ),
        _cell(
            "code",
            "import pathlib\n"
            f"SOURCES = {json.dumps(sources, indent=0)}\n"
            "root = pathlib.Path('/content/hbench')\n"
            "for rel, text in SOURCES.items():\n"
            "    p = root / rel\n"
            "    p.parent.mkdir(parents=True, exist_ok=True)\n"
            "    p.write_text(text)\n"
            "print(len(SOURCES), 'files written')",
        ),
        _cell(
            "code",
            "import sys\n"
            "run_env = dict(os.environ, PYTHONPATH=str(root / 'src'))\n"
            "for model in MODELS:\n"
            "    subprocess.run(['ollama', 'pull', model], check=True)\n"
            "    cmd = [sys.executable, '-m', 'harnessbench.cli', 'run', '--model', 'ollama:' + model,\n"
            "           '--workers', str(WORKERS), '--max-seconds', '36000',\n"
            "           '--out', 'results/colab', '--hardware', HARDWARE, '--allow-no-sandbox']\n"
            "    out = subprocess.run(cmd, cwd=root, env=run_env, capture_output=True, text=True)\n"
            "    print(model, out.stdout.strip(), out.stderr.strip()[-500:])\n"
            "    subprocess.run(['ollama', 'stop', model])",
        ),
        _cell(
            "code",
            "from harnessbench.colab import output_name\n"
            "OUTPUTS = [root / output_name(m) for m in MODELS]\n"
            "for f in OUTPUTS:\n"
            "    n = sum(1 for _ in open(f)) if f.exists() else 0\n"
            "    print('Raw rows:', f, n, 'rows')\n"
            "print('Copy these files into results/colab/ in the repository, then run make report.')\n"
            "from google.colab import files\n"
            "for f in OUTPUTS:\n"
            "    if f.exists():\n"
            "        files.download(str(f))",
        ),
    ]
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def write_notebook(path: Path, models: list[str] | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(build_notebook(models), indent=1) + "\n")
    return path
