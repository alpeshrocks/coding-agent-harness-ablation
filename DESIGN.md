# Design

## The question

Freehand (arXiv 2612.02442) argues that frontier models do best with a harness that makes
few decisions for them: a shell, a memory they manage, and a usage meter. The same paper
reports that weaker models do better again with the prescriptive first-party harnesses.
The harness-design study (arXiv 2609.20804) finds planning helps weaker models, typed tools
help models with weak bash skills, and context management matters most when the window is
tight. This repository asks the small-model version of both: on a laptop, with 0.5B to 7B
local models, which components help, which hurt, and does the answer change with size?

## One loop, six switches

`agent.py` is one loop. `HarnessConfig` switches six components, each between a
"less scaffolding" and a "more scaffolding" level:

| Factor | Level 0 | Level 1 |
| --- | --- | --- |
| A prompt | three sentences: task, protocol | adds a five-step workflow and rules |
| B actions | one bash command per reply | seven typed tools, no shell |
| C plan | none | a forced planning call before acting, pinned in the system prompt |
| D context | none; passing the budget ends the episode | old outputs elided, oldest first |
| E memory | none | `NOTES.md` shown before every step |
| F meter | hidden | steps and tokens used, shown after every step |

Everything else is shared: 10 steps, a 40,000-token budget, 384 output tokens per call,
greedy decoding, a 12,000-character context budget, a 4,000-character cap on any single
output, the same sandbox and the same verifier.

### Alternatives considered

- **Native tool calling instead of text protocols.** Ollama supports it for some models,
  MLX does not, and small models emit malformed calls in model-specific ways. A text
  protocol parsed the same lenient way for every model keeps the comparison about the
  harness, not about each server's tool-call parser.
- **Typed tools plus a `run` tool.** Most typed-tool harnesses keep a shell. Leaving it out
  makes factor B a clean "shell versus no shell" contrast. Every task stays solvable with
  typed tools: `run_python` covers anything a pipeline would do.
- **Overflow handling for "no context management".** A real harness without management
  either errors or lets the server truncate the front of the prompt, which silently drops
  the instructions. Ending the episode as an overflow is the honest version of the first
  and matches how 2609.20804 counts overflow failures.
- **Context budget in characters.** Token budgets would differ per tokenizer. Characters
  give every model the same amount of history; the server's window (8,192 tokens) is large
  enough that it never truncates below the budget.

## The design

The full factorial is 64 harnesses. The study uses the 2^(6-3) fraction with generators
D = AB, E = AC, F = BC: 8 harnesses, resolution III. Each main effect is the difference
between two groups of 4 harnesses and is aliased with two-factor interactions (listed in
`results/RESULTS.md`). A resolution III fraction cannot hold both the everything-off and
the everything-on harness: its defining words would all need even length of at least 4,
which is a [6,3,4] binary code, and the Griesmer bound says such a code needs length 7.
So this fraction holds everything-on and three anchors are added:

- `000000` bash-only minimal: the baseline that could embarrass every component.
- `000011` Freehand-style: bash, minimal prompt, notes and meter.
- `111s11` most prescriptive with staged summarization instead of elision alone.

Together with `111111` (in the fraction), that gives both baselines the brief asks for.

## Tasks

36 frozen tasks in three groups of 12: shell and text work, Python repair and
implementation with hidden tests, and long or multi-step tasks whose naive outputs fill the
context. Files are generated from a seed fixed by the task id. Four separate development
tasks (`D01`-`D04`) were the only ones used while writing prompts and parsers; the probe
that sized the study ran only on them. Each raw row records the suite fingerprint, and the
report ignores rows from any other version of the suite. `oracle.py` holds a reference
solution for every task; the tests check that each one passes in the sandbox and that the
untouched workspace fails.

## Sandbox

Commands are checked against an allowlist (no network tools, no shells, no command
substitution, no absolute paths or `..`), run with an empty environment and a PATH holding
only links to allowed programs, killed with their process group after 10 seconds, and on
macOS run under `sandbox-exec` with a profile that denies the network, writes outside the
workspace and reads under `/Users`. Real-model runs refuse to start without
`sandbox-exec`. The Colab notebook overrides that refusal with an explicit flag, because
the VM is thrown away afterwards.

## Statistics

- Success rates with Wilson 95% intervals; n is the number of tasks in the cell.
- Paired differences between harnesses with a percentile bootstrap over tasks (4,000
  resamples), plus the count of tasks only one side solved.
- Main effects use only tasks that have all 8 fraction rows, bootstrapped over tasks.
- Tokens per success is all tokens spent in the cell divided by successes, so failed
  episodes count against a harness. The probe sent the same prompt twice and Ollama
  reported the same prompt count (831) both times, so prompt counts include any cached
  prefix: they measure what each call sends, as an API would bill it.

## What actually ran

The probe measured about 28 seconds per 3B episode on the development tasks and no gain
from 4 concurrent requests, so the local plan was cut to the two baselines on Llama 3.2
3B before any suite run (see `study.py`). Both ran on all 36 tasks; one more chunk with
the remaining budget ran the Freehand-style harness on 10 tasks. Every chunk is listed in
`results/run_log.txt`. The Colab notebook carries the full design for five models.

## What would change with more time

- Several seeds per cell with sampling, which would separate harness effects from greedy
  decoding luck.
- A resolution IV fraction (16 runs) to free main effects from two-factor aliases.
- Models from one family at every size; here the 3B is Llama and the rest are Qwen.
- Harder, longer tasks, where context management and notes should matter more.
