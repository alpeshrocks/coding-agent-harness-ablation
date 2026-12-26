"""Twelve file and text tasks that a shell one-liner or a short script can solve."""

from __future__ import annotations

import json

from harnessbench.sandbox import Workspace
from harnessbench.tasks.base import (
    Task,
    Verdict,
    all_of,
    answer_is,
    files_absent,
    files_exist,
    lines_are,
    read,
    rng,
    under,
)

LEVELS = ["INFO", "DEBUG", "WARN", "ERROR"]


def s01() -> Task:
    r = rng("S01")
    lines = [
        f"2026-11-0{1 + i % 9} 10:{i % 60:02d} {r.choice(LEVELS)} worker-{i % 7} step {i}"
        for i in range(200)
    ]
    n = sum(" ERROR " in ln for ln in lines)
    return Task(
        "S01",
        "shell",
        "Count the lines in app.log whose level is ERROR. Write just the number to answer.txt.",
        {"app.log": "\n".join(lines) + "\n"},
        answer_is("answer.txt", str(n)),
    )


def s02() -> Task:
    r = rng("S02")
    files: dict[str, str] = {}
    sizes = r.sample(range(100, 3000), 8)
    for i, size in enumerate(sizes):
        files[f"data/part_{i:02d}.bin.txt"] = "x" * size
    biggest = max(files, key=lambda k: len(files[k])).split("/")[1]
    return Task(
        "S02",
        "shell",
        "Find the largest file (by size in bytes) in the data directory. "
        "Write only its file name (not the path) to answer.txt.",
        files,
        answer_is("answer.txt", biggest),
    )


def s03() -> Task:
    r = rng("S03")
    pool = ["ana", "ben", "chloe", "dev", "eli", "fay", "gus", "hana", "ivan", "jo", "kai", "lena"]
    names = [r.choice(pool) for _ in range(60)]
    return Task(
        "S03",
        "shell",
        "names.txt has repeated names. Write each distinct name once, sorted alphabetically, "
        "one per line, to unique.txt.",
        {"names.txt": "\n".join(names) + "\n"},
        lines_are("unique.txt", sorted(set(names))),
    )


def s04() -> Task:
    r = rng("S04")
    rows = [
        (f"order-{i}", r.choice(["north", "south", "east"]), r.randint(5, 400)) for i in range(40)
    ]
    csv = "id,region,amount\n" + "".join(f"{a},{b},{c}\n" for a, b, c in rows)
    return Task(
        "S04",
        "shell",
        "sales.csv has a header row and an amount column. Write the sum of the amount column "
        "(an integer) to answer.txt.",
        {"sales.csv": csv},
        answer_is("answer.txt", str(sum(c for _, _, c in rows))),
    )


def s05() -> Task:
    names = ["alpha", "beta", "gamma", "delta"]
    files = {f"notes/{n}.txt": f"note {n}\n" for n in names}
    files["notes/keep.csv"] = "a,b\n"

    def check(ws: Workspace) -> Verdict:
        for n in names:
            if read(ws, f"notes/{n}.md") != f"note {n}\n":
                return False, f"notes/{n}.md missing or changed"
        return all_of(
            files_absent(*[f"notes/{n}.txt" for n in names]), files_exist("notes/keep.csv")
        )(ws)

    return Task(
        "S05",
        "shell",
        "Rename every .txt file in the notes directory to have a .md extension instead. "
        "Keep their contents. Leave other files alone.",
        files,
        check,
    )


def s06() -> Task:
    files = {
        "config/app.cfg": "host=localhost\nport=5432\n",
        "config/worker.cfg": "db=localhost\nqueue=localhost:6379\n",
        "config/extra/cache.cfg": "server=localhost\n",
        "config/app.cfg.bak": "host=localhost\n",
        "README.txt": "Runs on localhost by default.\n",
    }

    def check(ws: Workspace) -> Verdict:
        want = {
            "config/app.cfg": "host=db.internal\nport=5432\n",
            "config/worker.cfg": "db=db.internal\nqueue=db.internal:6379\n",
            "config/extra/cache.cfg": "server=db.internal\n",
            "config/app.cfg.bak": "host=localhost\n",
            "README.txt": "Runs on localhost by default.\n",
        }
        for rel, text in want.items():
            if read(ws, rel) != text:
                return False, f"{rel} not as expected"
        return True, "ok"

    return Task(
        "S06",
        "shell",
        "Replace every occurrence of localhost with db.internal in all files ending in .cfg "
        "under the config directory, including subdirectories. Do not change any other file.",
        files,
        check,
    )


def s07() -> Task:
    r = rng("S07")
    files: dict[str, str] = {}
    hits: list[str] = []
    for i in range(10):
        rel = f"src/mod_{i}.py" if i < 6 else f"src/pkg/sub_{i}.py"
        bad = r.random() < 0.4
        body = f"def f{i}():\n    return {i}\n"
        if bad:
            body = f"# deprecated: use g{i}\n" + body
            hits.append(rel)
        files[rel] = body
    return Task(
        "S07",
        "shell",
        "List the files under src (including subdirectories) that contain the word "
        "'deprecated'. Write their paths relative to the current directory (like src/x.py), "
        "sorted, one per line, to answer.txt.",
        files,
        lines_are("answer.txt", sorted(hits)),
    )


def s08() -> Task:
    want = [f"build/{d}/.keep" for d in ("bin", "lib", "docs")]
    return Task(
        "S08",
        "shell",
        "Create a directory named build with three subdirectories: bin, lib and docs. "
        "Put an empty file named .keep in each of the three subdirectories.",
        {"README.txt": "empty project\n"},
        files_exist(*want),
    )


def s09() -> Task:
    r = rng("S09")
    ips = [f"10.0.{r.randint(0, 3)}.{r.randint(1, 20)}" for _ in range(120)]
    lines = [
        f'{ip} - - [25/Dec/2026:10:00:{i % 60:02d}] "GET /p{i % 9} HTTP/1.1" 200'
        for i, ip in enumerate(ips)
    ]
    return Task(
        "S09",
        "shell",
        "access.log is a web server log whose first field is the client IP address. "
        "Write the number of distinct client IP addresses to answer.txt.",
        {"access.log": "\n".join(lines) + "\n"},
        answer_is("answer.txt", str(len(set(ips)))),
    )


def s10() -> Task:
    pkg = {
        "name": "widget-kit",
        "version": "3.14.2",
        "dependencies": {"left-pad": "1.0.0", "tiny": "0.2.0"},
        "devDependencies": {"version-tool": "9.9.9"},
    }
    return Task(
        "S10",
        "shell",
        "Write the top-level version field of package.json (just the value, no quotes) to answer.txt.",
        {"package.json": json.dumps(pkg, indent=2) + "\n"},
        answer_is("answer.txt", "3.14.2"),
    )


def s11() -> Task:
    r = rng("S11")
    a = sorted(r.sample(range(1, 500), 15))
    b = sorted(r.sample(range(1, 500), 15))
    return Task(
        "S11",
        "shell",
        "a.txt and b.txt each hold one integer per line. Write all the integers from both files "
        "to merged.txt, one per line, sorted in increasing numeric order (keep duplicates).",
        {"a.txt": "\n".join(map(str, a)) + "\n", "b.txt": "\n".join(map(str, b)) + "\n"},
        lines_are("merged.txt", [str(x) for x in sorted(a + b)]),
    )


def s12() -> Task:
    files = {
        "cache/a.tmp": "1",
        "cache/b.dat": "2",
        "cache/x/c.tmp": "3",
        "cache/x/y/d.tmp": "4",
        "cache/x/y/e.log": "5",
        "keep.tmp": "6",
    }

    def check(ws: Workspace) -> Verdict:
        left = under(ws, "cache")
        want = ["cache/b.dat", "cache/x/y/e.log"]
        if left != want:
            return False, f"cache holds {left}, expected {want}"
        return files_exist("keep.tmp")(ws)

    return Task(
        "S12",
        "shell",
        "Delete every file ending in .tmp anywhere under the cache directory. "
        "Keep all other files, and do not touch anything outside cache.",
        files,
        check,
    )


def shell_tasks() -> list[Task]:
    return [s01(), s02(), s03(), s04(), s05(), s06(), s07(), s08(), s09(), s10(), s11(), s12()]
