"""Twelve tasks with long outputs or several steps, where context, notes and plans can matter."""

from __future__ import annotations

import json

from harnessbench.sandbox import Workspace
from harnessbench.tasks.base import (
    Task,
    Verdict,
    all_of,
    answer_is,
    files_exist,
    lines_are,
    pytest_like,
    read,
    rng,
)

STATUSES = [200, 200, 200, 201, 204, 301, 404, 500]


def l01() -> Task:
    r = rng("L01")
    lines = []
    target = r.randint(150, 350)
    for i in range(400):
        status = 503 if i == target else r.choice(STATUSES)
        lines.append(
            f"t={i:04d} req=r{r.randint(10**6, 10**7 - 1)} path=/api/v{i % 3} status={status}"
        )
    rid = lines[target].split()[1].split("=")[1]
    return Task(
        "L01",
        "long",
        "server.log has one request with status=503. Write that request's id (the value after "
        "req=, like r1234567) to answer.txt.",
        {"server.log": "\n".join(lines) + "\n"},
        answer_is("answer.txt", rid),
    )


def l02() -> Task:
    r = rng("L02")
    files: dict[str, str] = {}
    total = 0
    for f in range(5):
        rows = ["item,qty,warehouse"]
        for _ in range(60):
            item = f"widget-{r.randint(1, 12)}"
            qty = r.randint(1, 50)
            if item == "widget-7":
                total += qty
            rows.append(f"{item},{qty},wh{f}")
        files[f"data/stock_{f}.csv"] = "\n".join(rows) + "\n"
    return Task(
        "L02",
        "long",
        "The CSV files in data/ list item, qty and warehouse. Write the total qty of item "
        "widget-7 across all the files (an integer) to answer.txt. Note widget-7 is not widget-17.",
        files,
        answer_is("answer.txt", str(total)),
    )


def l03() -> Task:
    r = rng("L03")
    words = [r.choice(["red", "green", "blue", "cyan", "teal", "gold"]) + str(i) for i in range(23)]

    def check(ws: Workspace) -> Verdict:
        return all_of(
            answer_is("count.txt", str(len(words))),
            lines_are("reversed.txt", list(reversed(words))),
            files_exist("done.flag"),
        )(ws)

    return Task(
        "L03",
        "long",
        "Do three things: (1) write the number of lines in input.txt to count.txt; "
        "(2) write the lines of input.txt in reverse order (last line first) to reversed.txt; "
        "(3) only after both are done, create an empty file named done.flag.",
        {"input.txt": "\n".join(words) + "\n"},
        check,
    )


def l04() -> Task:
    ini = "[server]\nhost = api.example.test\nport = 8443\ndebug = false\n[limits]\nworkers = 6\nname = blue-pool\n"

    def check(ws: Workspace) -> Verdict:
        text = read(ws, "settings.json")
        if text is None:
            return False, "settings.json missing"
        try:
            got = json.loads(text)
        except ValueError:
            return False, "settings.json is not valid JSON"
        want = {
            "host": "api.example.test",
            "port": 8443,
            "debug": False,
            "workers": 6,
            "name": "blue-pool",
        }
        return (got == want, "ok" if got == want else f"got {got}")

    return Task(
        "L04",
        "long",
        "Convert settings.ini into settings.json: one flat JSON object with the five keys host, "
        "port, debug, workers and name (ignore the section headers). Numbers must be JSON "
        "numbers and true/false must be JSON booleans.",
        {"settings.ini": ini},
        check,
    )


def l05() -> Task:
    r = rng("L05")
    files: dict[str, str] = {}
    hit = r.randint(0, 29)
    for i in range(30):
        body = [f"{r.choice(['INFO', 'WARN', 'ERROR'])} job {j} ok" for j in range(25)]
        if i == hit:
            body[r.randint(0, 24)] = "FATAL job crashed with code 137"
        files[f"logs/node{i:02d}.log"] = "\n".join(body) + "\n"
    return Task(
        "L05",
        "long",
        "Exactly one file in logs/ contains the word FATAL. Write that file's name (like "
        "node00.log, no directory) to answer.txt.",
        files,
        answer_is("answer.txt", f"node{hit:02d}.log"),
    )


def l06() -> Task:
    script = (
        "prices = {'apple': 3, 'pear': 4, 'plum': 2}\n"
        "basket = ['apple', 'plum', 'pear', 'apple']\n"
        "total = 0\nfor item in basket:\n    total += prices[item + 's']\n"
        "print(f'total={total}')\n"
    )
    return Task(
        "L06",
        "long",
        "report.py crashes when run with python3. Run it, find the bug from the error, fix "
        "report.py, then write the line it prints to out.txt.",
        {"report.py": script},
        all_of(
            answer_is("out.txt", "total=12"),
            pytest_like("import runpy\nrunpy.run_path('report.py')\nprint('ALL PASSED')\n"),
        ),
    )


def l07() -> Task:
    r = rng("L07")
    rows = ["id,name,dept,salary"]
    eng: list[int] = []
    for i in range(300):
        dept = r.choice(["eng", "ops", "sales", "eng-tools"])
        sal = r.randint(40, 200) * 1000
        if dept == "eng":
            eng.append(sal)
        rows.append(f"{i},person{i},{dept},{sal}")
    avg = round(sum(eng) / len(eng))
    return Task(
        "L07",
        "long",
        "employees.csv has columns id,name,dept,salary. Compute the average salary of people "
        "whose dept is exactly eng (not eng-tools), rounded to the nearest integer, and write it "
        "to answer.txt.",
        {"employees.csv": "\n".join(rows) + "\n"},
        answer_is("answer.txt", str(avg)),
    )


def l08() -> Task:
    r = rng("L08")
    noise = ["Lorem notes follow.", "Ignore this line.", "Status: pending.", "Version 2 draft."]

    def page(next_line: str) -> str:
        body = [r.choice(noise) for _ in range(12)]
        body.insert(r.randint(0, 12), next_line)
        return "\n".join(body) + "\n"

    files = {
        "README.txt": page("NEXT: steps/alpha.txt"),
        "steps/alpha.txt": page("NEXT: steps/beta.txt"),
        "steps/beta.txt": page("NEXT: steps/gamma.txt"),
        "steps/gamma.txt": page("NEXT: steps/delta.txt"),
        "steps/delta.txt": page("FINAL WORD: lighthouse"),
        "steps/decoy.txt": page("FINAL WORD: submarine"),
    }
    return Task(
        "L08",
        "long",
        "Start at README.txt and follow each 'NEXT:' line to the next file until you reach a "
        "line 'FINAL WORD: ...'. Write that final word to answer.txt.",
        files,
        answer_is("answer.txt", "lighthouse"),
    )


def l09() -> Task:
    return Task(
        "L09",
        "long",
        "Two modules have bugs. In geo.py, area(w, h) must return w * h. In temp.py, c_to_f(c) "
        "must return c * 9 / 5 + 32. Fix both.",
        {
            "geo.py": "def area(w, h):\n    return w + h\n",
            "temp.py": "def c_to_f(c):\n    return c * 5 / 9 + 32\n",
        },
        pytest_like(
            "import sys\nsys.path.insert(0, '.')\nfrom geo import area\nfrom temp import c_to_f\n"
            "assert area(3, 4) == 12\nassert c_to_f(100) == 212\nassert c_to_f(0) == 32\n"
            "print('ALL PASSED')\n"
        ),
    )


def l10() -> Task:
    r = rng("L10")
    users = ["ann", "bo", "cy", "di", "ed", "flo", "gil", "hal"]
    hosts = ["mail.test", "corp.test", "Example.Test"]
    lines = []
    for _ in range(80):
        kind = r.random()
        u, h = r.choice(users), r.choice(hosts)
        if kind < 0.6:
            lines.append(f"{u.upper() if r.random() < 0.3 else u}@{h}")
        elif kind < 0.75:
            lines.append(f"{u}{h}")
        elif kind < 0.9:
            lines.append(f"{u}@@{h}")
        else:
            lines.append(f"{u}@localhost")

    def valid(e: str) -> bool:
        return e.count("@") == 1 and "." in e.split("@")[1]

    want = sorted({e.lower() for e in lines if valid(e)})
    return Task(
        "L10",
        "long",
        "emails.txt has one address per line, some invalid. An address is valid if it has "
        "exactly one @ and the part after the @ contains a dot. Write the valid addresses, "
        "lowercased, without duplicates, sorted, one per line, to clean.txt.",
        {"emails.txt": "\n".join(lines) + "\n"},
        lines_are("clean.txt", want),
    )


def l11() -> Task:
    primes = [n for n in range(2, 200) if all(n % d for d in range(2, int(n**0.5) + 1))]
    return Task(
        "L11",
        "long",
        "Write every prime number below 200 to primes.txt, one per line, in increasing order.",
        {"README.txt": "empty project\n"},
        lines_are("primes.txt", [str(p) for p in primes]),
    )


def l12() -> Task:
    r = rng("L12")
    rows = []
    n = 0
    for i in range(250):
        kind = r.choice(["view", "purchase", "refund", "purchase"])
        amount = r.randint(1, 120)
        if kind == "purchase" and amount > 50:
            n += 1
        rows.append(json.dumps({"id": i, "type": kind, "amount": amount}))
    return Task(
        "L12",
        "long",
        "events.jsonl has one JSON object per line. Count the events whose type is purchase and "
        "whose amount is greater than 50. Write the count to answer.txt.",
        {"events.jsonl": "\n".join(rows) + "\n"},
        answer_is("answer.txt", str(n)),
    )


def long_tasks() -> list[Task]:
    return [l01(), l02(), l03(), l04(), l05(), l06(), l07(), l08(), l09(), l10(), l11(), l12()]
