# Colab notebook

`colab_harness.ipynb` runs the full design (all 11 harnesses on the 36 frozen tasks) for
each model in its `MODELS` cell, using Ollama on the Colab GPU with the same Q4 weights as
the local runs. It is generated from `src/` by `scripts/build_colab_notebook.py`; a test
fails if the committed notebook is out of date.

- **GPU:** T4 (free tier) is enough for every model up to 14B Q4 (about 9 GB). An L4 or
  A100 roughly halves the time.
- **Expected time (an estimate, not a measurement):** about 8 hours on a T4 for all five
  models, or about 4 hours on an L4 or A100. Reasoning: on the Mac, Llama 3.2 3B used on
  average 2,378 tokens per bash-only episode and 11,587 per most-prescriptive episode
  (`results/RESULTS.md`), about 90% of them prompt tokens. Taking roughly 8,000 tokens as
  the mean over all 11 harnesses, one model's 396 episodes are about 2.9 million prompt
  and 0.3 million output tokens. Assuming a T4 prefills about 1,000 tokens per second and,
  with 4 parallel requests, decodes about 75 tokens per second for a 7B Q4 model, that is
  about 2 hours for the 7B, about 4 hours for the 14B and under 2 hours for the three
  small models together. Split `MODELS` across sessions if a session limit is shorter.
- **Output:** one JSONL file per model under `results/colab/`, named in the last cell, with
  the local row schema plus `"hardware": "colab-<gpu>"`. Copy them into `results/colab/`
  in the repository and run `make report`. Until then the Colab section of
  `results/RESULTS.md` says "not yet run".
- **Downloads on Colab:** the Ollama installer and the model weights (about 0.4 GB for
  0.5B, 1 GB for 1.5B, 2 GB for 3B, 4.7 GB for 7B and 9 GB for 14B). Nothing is
  downloaded on the Mac.
- **Resuming:** rows are appended as episodes end. If the runtime disconnects, rerun from
  the top: finished episodes are skipped only if the earlier files are still on the VM, so
  download them first when a session is about to expire.
- **Safety:** macOS `sandbox-exec` is not available on Linux, so the notebook passes
  `--allow-no-sandbox`. The allowlist, the empty environment, the workspace-only PATH and
  the timeouts still apply. Run it only on a disposable Colab VM.
