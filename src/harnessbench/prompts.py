"""Prompt text for each harness component. Kept in one place so the levels can be compared."""

from __future__ import annotations

from harnessbench.harness import HarnessConfig

NOTES_FILE = "NOTES.md"

BASH_PROTOCOL = (
    "Reply with exactly one shell command inside a ```bash code block. You will see its output. "
    "When the task is finished, reply with DONE."
)

TOOLS_PROTOCOL = """Reply with exactly one tool call: a JSON object inside a ```json code block, like
```json
{"tool": "read_file", "args": {"path": "notes.txt"}}
```
Tools:
- list_files(path=".") lists files under a directory with their sizes
- read_file(path, start=1, end=200) shows numbered lines of a file
- write_file(path, content) creates or overwrites a file
- replace_in_file(path, old, new) replaces every occurrence of a string in a file
- grep(pattern, path=".") searches files for a regular expression, shows file:line:text
- run_python(path) runs a Python file and shows its output
- finish() ends the task when it is done"""

PROCEDURE = """Work in this order:
1. Explore: look at the relevant files before changing anything. Prefer short views (head, grep, wc) to printing whole files.
2. Decide the smallest change that solves the task.
3. Make the change.
4. Verify the result: show the output file or run the code.
5. Only then finish.
Rules: one action per reply. Never ask the user questions. If an action fails, change it before trying again. Write answers exactly in the format the task asks for, with no extra words."""

MEMORY_TEXT = (
    f"You have a notes file, {NOTES_FILE}, in the working directory. Whatever it contains is shown "
    "to you before every step, even after old messages are removed. Use it to record findings "
    "and progress."
)

METER_TEXT = (
    "After each step you will see how many steps and tokens you have used out of your budget."
)

PLAN_REQUEST = (
    "Before acting, write a short numbered plan (3 to 6 steps) for this task. "
    "Do not run anything yet and do not write a command or tool call."
)

SUMMARY_REQUEST = (
    "Old messages are about to be removed to save space. Write a short summary of what you have "
    "learned and done so far and what remains, with exact file names and values. "
    "Do not write a command or tool call."
)


def system_prompt(cfg: HarnessConfig, allowed: list[str]) -> str:
    parts = ["You are an agent working in a project directory on a Unix-like machine."]
    parts.append(TOOLS_PROTOCOL if cfg.actions == "tools" else BASH_PROTOCOL)
    if cfg.prompt == "procedural":
        parts.append(PROCEDURE)
        if cfg.actions == "bash":
            parts.append("Allowed programs: " + " ".join(allowed) + ". No network access.")
    if cfg.memory:
        parts.append(MEMORY_TEXT)
    if cfg.meter:
        parts.append(METER_TEXT)
    return "\n\n".join(parts)


def task_message(task_prompt: str) -> str:
    return f"Task: {task_prompt}"
