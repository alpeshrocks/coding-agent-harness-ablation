# Superseded rows

Two bash-only (`000000`) episodes of Llama 3.2 3B, tasks `S07` and `L01`, ran with a bug in
the command checker: it refused valid commands that used `[ -s file ]` tests or find's
escaped parentheses `\( ... \)`, treating the option after them as a program name. The
checker was fixed (tests added in `tests/test_sandbox.py`) and both episodes were rerun
with the fixed checker; the rows in `results/raw/` are the reruns. Both failed again, now
without any refused command. The original rows and transcripts are kept here for the
record; the report does not read this folder. No other recorded refusal was caused by the
bug.
