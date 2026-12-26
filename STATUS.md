# STATUS

## Done (build finished 2026-12-26)
- Code, 36 frozen tasks (fingerprint 80d1e2f415bce830), 4 dev tasks, oracle, 2^(6-3) design + 3 anchors, runner, stats, report, demo, Colab notebook generator, 88 tests.
- Local runs, Llama 3.2 3B: 000000 and 111111 on all 36 tasks; 000011 on 10 tasks. Probe in results/probe/. Job list in results/run_log.txt.
- Checker bug (false refusals in bash mode) fixed; 5 affected episodes rerun; originals in results/superseded/.
- Heavy budget: 55.0 of 60 minutes used. No jobs queued or running.

## Not run
- 8-run fraction, 111s11 anchor, MLX 0.5B/1.5B, Qwen 7B locally; full design via notebooks/colab_harness.ipynb (lead runs it).

## Next (for whoever resumes)
- Drop Colab JSONL files into results/colab/ and run `make report`; then rewrite the README findings.
