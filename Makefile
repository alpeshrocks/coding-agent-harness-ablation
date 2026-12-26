.PHONY: setup lint typecheck test check results report demo design

MODEL ?= ollama:llama3.2:latest
WORKERS ?= 1
CHUNKS ?= 1

setup:  ## install the locked dependencies (add `uv sync --extra mlx` for the MLX models)
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy

test:
	uv run pytest

check: lint typecheck test

results:  ## run unfinished chunks for MODEL through the heavy queue (needs Ollama or MLX), then rebuild the report
	uv run python scripts/run_study.py --model $(MODEL) --workers $(WORKERS) --max-chunks $(CHUNKS)
	uv run hbench report

report:  ## rebuild results/summary.json, results/RESULTS.md and the README tables from raw rows
	uv run hbench report

demo:  ## offline: scripted episodes in the sandbox plus one recorded real episode; calls no model
	uv run hbench demo

design:  ## print the fractional design and the study plan
	uv run hbench design
