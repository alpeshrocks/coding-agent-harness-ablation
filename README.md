# coding-agent-harness-ablation

This repository measures which parts of a coding-agent harness help or hurt small local
models. It runs one agent loop with six components that can be switched on or off, a
frozen suite of 36 shell and code tasks with deterministic checks, and a fractional
factorial design over the components. The question comes from Freehand: The Bitter Lesson
Comes to Agent Harnesses (Zeng et al., [arXiv 2612.02442](https://arxiv.org/abs/2612.02442), code at github.com/microsoft/FreeHand)
and An Empirical Study of Harness Design for Coding Agents (Fan et al., [arXiv 2609.20804](https://arxiv.org/abs/2609.20804)).
So far only three harnesses have run, all on Llama 3.2 3B. The most prescriptive harness
solved 10 of 36 tasks and bash-only minimal solved 5 of 36, but the 95% interval on the
paired difference runs from -3 to +31 points, so the gap is not statistically reliable.
The per-component effects have not been run yet.

## What I found

One model ran locally, Llama 3.2 3B, on three harnesses: the two baselines on all 36
tasks and the Freehand-style harness on 10. The component effects and the 0.5B-to-7B
crossover are not yet run, so these results answer a narrower question than the one the
repository is built for.

- The most prescriptive harness looked better, but the difference is not reliable. It
  solved 10 of 36 tasks; bash-only minimal solved 5 of 36. Paired over the same tasks
  that is +14 points with a 95% bootstrap interval of -3 to +31 (8 tasks only
  prescriptive solved, 3 only bash-only solved). The direction matches what Freehand
  reports for weaker models, but the interval includes no difference.
- Prescriptive cost far more: 11,587 tokens per episode against 2,378, and 41,715 tokens
  per success against 17,122.
- The two baselines failed in opposite ways. Bash-only stopped on its own in 34 of 36
  episodes, after 3.7 steps on average, usually with a wrong answer. Prescriptive hit the
  10-step limit in 23 of 36, and 18% of its replies were unusable: 26 had no tool call at
  all and 34 asked for a shell program as a tool (`cut`, `wc`, `sort`, `cat`, `mkdir`,
  `rm`, `find`, `uniq`) that the typed action space does not have.
- Adding notes and a usage meter to the bash harness changed nothing on 10 tasks. The
  Freehand-style harness and bash-only minimal solved the same 2 of those 10.
- Context management never came into play, because no episode passed the context budget.

<!-- results:begin -->
| Model | bash-only minimal (baseline) | Freehand-style: bash, notes, meter | most prescriptive (baseline) | most prescriptive, summarization |
| --- | --- | --- | --- | --- |
| Llama 3.2 3B, Ollama Q4 | 5/36 (6% to 29%) | 2/10 (6% to 51%) | 10/36 (16% to 44%) | not yet run |

| Component switched on | Llama 3.2 3B, Ollama Q4 |
| --- | --- |
| procedural prompt | not yet run |
| typed tools instead of bash | not yet run |
| forced planning call | not yet run |
| elision of old outputs | not yet run |
| notes file | not yet run |
| usage meter | not yet run |

- Llama 3.2 3B, Ollama Q4: 72 of 72 planned episodes (complete).
<!-- results:end -->

Every number comes from `results/raw/*.jsonl` through `make report`. The full tables,
including tokens per success, how episodes ended and every refused command, are in
[results/RESULTS.md](results/RESULTS.md).

## Not yet run

Locally only Llama 3.2 3B ran: both baselines on all 36 tasks and the Freehand-style
harness on 10 (C01-C04, L01-L03, S01-S03, the first in run order). The 8-run fraction,
the summarization anchor and the 0.5B, 1.5B and 7B models are "not yet run", so the
main-effects table is empty.

The 3B model took 20 to 45 seconds per episode on this shared Mac (4 concurrent requests
were no faster), and 55 of the 60 heavy-queue minutes went to the probe, the baselines
and one Freehand chunk. The full design for one 3B model is 396 episodes, roughly 3 to 5
hours of queue time; the 7B needs about twice that. The Colab notebook carries the full
design for five models. MLX is installed but unused, and the Colab section of the results
stays "not yet run" until the lead runs the notebook.

## Quick start

You need [uv](https://docs.astral.sh/uv/). Model runs also need macOS (for
`sandbox-exec`) and [Ollama](https://ollama.com) with `llama3.2` pulled.

```bash
make setup
make check        # ruff, format, mypy strict, pytest
make demo         # offline: scripted episodes in the sandbox, plus a recorded real one
make design       # the fractional design and the local plan
make report       # rebuild results/RESULTS.md and the tables above from raw rows
make results MODEL=ollama:llama3.2:latest   # run unfinished chunks through the heavy queue
```

`uv run hbench run --model ollama:llama3.2:latest --harness 000011 --tasks S01,L03` runs
any harness on any tasks. Harness keys are one digit per component, in the order of the
table below; `s` in the fourth place means staged summarization.

## How it works

```mermaid
flowchart LR
    T[Task + seeded files] --> W[Temp workspace]
    H[HarnessConfig: 6 switches] --> P[Prompt, tools, plan call]
    P --> M[Local model]
    M -->|one command or tool call| S{Allowlist check}
    S -->|refused, with reason| M
    S --> X[bash under sandbox-exec, 10 s timeout]
    X --> C[Context policy: none, elide, summarize]
    C -->|notes and meter if on| M
    M -->|DONE| V[Deterministic verifier]
    V --> R[One raw row per episode]
```

| Component | Level 0 | Level 1 |
| --- | --- | --- |
| prompt | three sentences | five-step workflow and rules |
| actions | one bash command per reply | seven typed tools, no shell |
| plan | none | forced planning call, pinned |
| context | none; overflow ends the episode | old outputs elided |
| memory | none | `NOTES.md` shown every step |
| meter | hidden | steps and tokens used, shown every step |

The full factorial is 64 harnesses. The study uses the 2^(6-3) resolution III fraction
(D = AB, E = AC, F = BC): 8 harnesses, so each main effect is estimable but aliased with
two-factor interactions. The fraction contains the everything-on harness. Three anchors
are added: everything off (the bash-only baseline), a Freehand-style harness (bash,
notes, meter), and everything on with summarization.

Every harness gets the same budget: 10 steps, 40,000 tokens, 384 output tokens per call,
greedy decoding, a 12,000-character context budget and a 4,000-character cap per output.

Commands pass an allowlist check, run with an empty environment and a PATH of allowed
programs only, and are killed after 10 seconds. On macOS they run under `sandbox-exec`,
which blocks the network, writes outside the workspace and reads under `/Users`.
Real-model runs refuse to start without it.

Each episode appends one row, so a run killed at the queue's time limit resumes where it
stopped.

See [DESIGN.md](DESIGN.md) for the alternatives considered.

## How it was tested

- 89 tests: allowlist cases (20 commands refused, 16 allowed), the macOS sandbox blocking
  an outside write, a network connection and a home-directory listing, timeouts and output
  caps, reply parsing, typed tools, context policies, the design's orthogonality and
  generators, Wilson intervals against known values, a planted-effect check for the main
  effect estimator, resumable runs, and the report on a partial run, a complete run, with
  and without Colab rows.
- Every task has a reference solution in `oracle.py`. A test runs all 40 through the
  agent loop and checks that each passes and that the untouched workspace fails.
- The 36 tasks were frozen (fingerprint `80d1e2f415bce830`, stored in every row) before
  any suite run. Prompts and parsers were developed on four separate tasks, `D01`-`D04`,
  which the probe in `results/probe/` also used. The report drops rows from any other
  suite version and all development rows.
- Greedy decoding repeats exactly: the probe ran seven of the same development episodes
  twice and got identical token counts and outcomes each time.

## Limits and failures seen

- A checker bug hit five episodes. The command allowlist at first refused some valid
  bash: `[ -s file ]` tests, find's escaped parentheses, sed and awk scripts that start
  with a slash (`sed '/^$/d'`), `while read line` and loops written over several lines.
  It refused 16 valid commands in five bash-only episodes (S07, L01, L04, L08, L11). The
  checker was fixed and tested, the five episodes were rerun, and the original rows are
  in `results/superseded/`. One of the five (L11) succeeded on the rerun. The bug only
  affected the bash harnesses.
- The coding assistant that built this repository wrote everything the models are judged
  on: the 36 tasks, their verifiers, the reference solutions and the prompts. No person
  has checked them.
- There is one greedy episode per task and harness. Each cell has at most 36 tasks, so
  intervals are wide. Greedy decoding repeats exactly here, so a rerun would not narrow
  them; more tasks or sampled seeds would.
- Model family is mixed with size. The 3B is Llama; the other sizes are Qwen.
- Every model talks to the harness through a text protocol, with no native tool calling,
  so typed tools here mean JSON in a code block. A model trained for native tool calls
  might do better with them.
- "No context management" ends the episode on overflow at 12,000 characters. A harness
  that lets the server truncate silently would fail differently.
- In the transcripts, Llama 3.2 3B in typed-tool mode invented tools (`cut`, `sort`),
  copied the harness's own `[NOTES.md]` and `[usage]` blocks into its replies as if they
  were output, and ran out of steps. In bash mode it used absolute paths such as `/data`
  and `$(...)` substitution (both refused by policy), put Python code in a bash block,
  and wrote the literal text `./answer.txt` as an answer. Counts are in
  `results/RESULTS.md`.
- Timings are not used for comparisons, because the Mac was shared with other builds
  (load average is stored with every row). Tokens and steps are the cost measures.

## Credits

- Freehand: The Bitter Lesson Comes to Agent Harnesses, Zeng et al., arXiv 2612.02442,
  code at github.com/microsoft/FreeHand. The Freehand-style anchor (shell, own notes,
  usage meter) follows its description; no code was taken from it.
- An Empirical Study of Harness Design for Coding Agents, Fan et al., arXiv 2609.20804.
  The planning, action-space and context-management factors, overflow counting and
  staged elision before summarization follow its setup.
- `../coding-agent-from-scratch` (same author, MIT) for the head-and-tail output
  truncation idea and the compaction approach; `../multi-agent-scaling-benchmark` (same
  author, MIT) for the chunked heavy-queue runner and the Ollama client shape.
- Fractional factorial designs: Box, Hunter and Hunter, Statistics for Experimenters.
- Models: Llama 3.2 (Meta, Llama 3.2 Community License), Qwen2.5 and Qwen2.5-Coder
  (Alibaba, Apache 2.0), served by Ollama and MLX.
