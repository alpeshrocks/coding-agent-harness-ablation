"""The frozen suite of 36 tasks, plus four separate development tasks.

The development tasks were the only ones used while writing prompts and parsers. The
suite fingerprint is recorded with every raw row, so a changed task cannot be mixed into
old results without notice.
"""

from __future__ import annotations

import hashlib

from harnessbench.tasks.base import Task, answer_is, lines_are, pytest_like
from harnessbench.tasks.code import HEAD, TAIL, code_tasks
from harnessbench.tasks.long import long_tasks
from harnessbench.tasks.shell import shell_tasks


def suite() -> list[Task]:
    return shell_tasks() + code_tasks() + long_tasks()


def dev_tasks() -> list[Task]:
    return [
        Task(
            "D01",
            "dev",
            "Count the lines in words.txt that start with the letter b. Write the number to answer.txt.",
            {"words.txt": "bat\napple\nbee\ncat\nbox\n"},
            answer_is("answer.txt", "3"),
        ),
        Task(
            "D02",
            "dev",
            "Write the lines of colors.txt in alphabetical order to sorted.txt.",
            {"colors.txt": "red\nblue\ngreen\n"},
            lines_are("sorted.txt", ["blue", "green", "red"]),
        ),
        Task(
            "D03",
            "dev",
            "util.py has double(x), which should return x times 2. Fix it.",
            {"util.py": "def double(x):\n    return x + 2\n"},
            pytest_like(HEAD + "from util import double\nassert double(5) == 10\n" + TAIL),
        ),
        Task(
            "D04",
            "dev",
            "Write the largest number in nums.txt to answer.txt.",
            {"nums.txt": "4\n19\n7\n"},
            answer_is("answer.txt", "19"),
        ),
    ]


def by_id(task_id: str) -> Task:
    for t in suite() + dev_tasks():
        if t.id == task_id:
            return t
    raise KeyError(task_id)


def suite_fingerprint() -> str:
    joined = "".join(t.fingerprint() for t in suite())
    return hashlib.sha256(joined.encode()).hexdigest()[:16]
