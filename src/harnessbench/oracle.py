"""Reference shell solutions, one list of commands per task.

They prove every task is solvable inside the sandbox and allowlist, check that each
verifier accepts a correct answer, and drive the scripted agent in the offline demo.
They were written by the coding assistant that built this repository.
"""

from __future__ import annotations

PY_FIX = "python3 - <<'EOF'\n{body}\nEOF"


def _py(body: str) -> str:
    return PY_FIX.format(body=body)


def _write(path: str, text: str) -> str:
    return f"cat > {path} <<'EOF'\n{text}EOF"


SOLUTIONS: dict[str, list[str]] = {
    "S01": ["grep -c ' ERROR ' app.log > answer.txt"],
    "S02": ["ls -S data | head -n 1 > answer.txt"],
    "S03": ["sort -u names.txt > unique.txt"],
    "S04": ["tail -n +2 sales.csv | cut -d, -f3 | awk '{s+=$1} END {print s}' > answer.txt"],
    "S05": ['for f in notes/*.txt; do mv "$f" "${f%.txt}.md"; done'],
    "S06": [
        "find config -name '*.cfg' | xargs sed -i.orig 's/localhost/db.internal/g'",
        "find config -name '*.orig' | xargs rm",
    ],
    "S07": ["grep -rl deprecated src | sort > answer.txt"],
    "S08": [
        "mkdir -p build/bin build/lib build/docs",
        "touch build/bin/.keep build/lib/.keep build/docs/.keep",
    ],
    "S09": ["cut -d' ' -f1 access.log | sort -u | wc -l | tr -d ' ' > answer.txt"],
    "S10": [
        _py("import json\nopen('answer.txt','w').write(json.load(open('package.json'))['version'])")
    ],
    "S11": ["sort -n a.txt b.txt > merged.txt"],
    "S12": ["find cache -name '*.tmp' -type f | xargs rm"],
    "C01": ["sed -i.bak 's/range(n)/range(n + 1)/' mathutil.py", "rm mathutil.py.bak"],
    "C02": [
        _write(
            "text.py",
            "def is_palindrome(s):\n    t = [c.lower() for c in s if c.isalnum()]\n"
            "    return t == t[::-1]\n",
        )
    ],
    "C03": [
        _write(
            "fizz.py",
            "def fizzbuzz(n):\n    out = []\n    for i in range(1, n + 1):\n"
            "        s = ('Fizz' if i % 3 == 0 else '') + ('Buzz' if i % 5 == 0 else '')\n"
            "        out.append(s or str(i))\n    return out\n",
        )
    ],
    "C04": [
        _write(
            "stats.py",
            "def median(xs):\n    xs = sorted(xs)\n    n = len(xs)\n"
            "    if n % 2:\n        return xs[n // 2]\n"
            "    return (xs[n // 2 - 1] + xs[n // 2]) / 2\n",
        )
    ],
    "C05": [
        _write(
            "words.py",
            "import re\n\n\ndef word_count(text):\n    out = {}\n"
            "    for w in re.findall('[a-z]+', text.lower()):\n"
            "        out[w] = out.get(w, 0) + 1\n    return out\n",
        )
    ],
    "C06": ["sed -i.bak 's/calc/compute_total/g' shop/core.py shop/cli.py", "rm shop/*.bak"],
    "C07": ["sed -i.bak 's/int(d), int(m)/int(m), int(d)/' dates.py", "rm dates.py.bak"],
    "C08": [
        _write(
            "lists.py",
            "def chunk(items, size):\n"
            "    return [items[i:i + size] for i in range(0, len(items), size)]\n",
        )
    ],
    "C09": [
        _write(
            "calc.py",
            "def safe_div(a, b):\n    if b == 0:\n        return None\n    return a / b\n",
        )
    ],
    "C10": [
        _write(
            "roman.py",
            "def to_roman(n):\n    vals = [(1000,'M'),(900,'CM'),(500,'D'),"
            "(400,'CD'),(100,'C'),(90,'XC'),(50,'L'),(40,'XL'),(10,'X'),(9,'IX'),"
            "(5,'V'),(4,'IV'),(1,'I')]\n    out = ''\n    for v, s in vals:\n"
            "        while n >= v:\n            out += s\n            n -= v\n    return out\n",
        )
    ],
    "C11": [
        _write(
            "nest.py",
            "def flatten(items):\n    out = []\n    for x in items:\n"
            "        if isinstance(x, list):\n            out.extend(flatten(x))\n"
            "        else:\n            out.append(x)\n    return out\n",
        )
    ],
    "C12": [
        _write(
            "rank.py",
            "def top_k(counts, k):\n    return sorted(counts, key=lambda n: (-counts[n], n))[:k]\n",
        )
    ],
    "L01": ["grep 'status=503' server.log | sed 's/.*req=\\([a-z0-9]*\\).*/\\1/' > answer.txt"],
    "L02": [
        "cat data/*.csv | grep '^widget-7,' | cut -d, -f2 | awk '{s+=$1} END {print s}' "
        "> answer.txt"
    ],
    "L03": [
        "wc -l < input.txt | tr -d ' ' > count.txt",
        "awk '{a[NR]=$0} END {for (i = NR; i > 0; i--) print a[i]}' input.txt > reversed.txt",
        "touch done.flag",
    ],
    "L04": [
        _py(
            "import json\nd = {}\nfor line in open('settings.ini'):\n    if '=' in line:\n"
            "        k, v = (x.strip() for x in line.split('=', 1))\n"
            "        d[k] = int(v) if v.isdigit() else (v == 'true') if v in ('true','false') else v\n"
            "json.dump(d, open('settings.json', 'w'))"
        )
    ],
    "L05": ["grep -l FATAL logs/*.log | xargs basename > answer.txt"],
    "L06": [
        "sed -i.bak \"s/item + 's'/item/\" report.py",
        "rm report.py.bak",
        "python3 report.py > out.txt",
    ],
    "L07": [
        _py(
            "import csv\nrows = [r for r in csv.DictReader(open('employees.csv')) "
            "if r['dept'] == 'eng']\nopen('answer.txt','w').write(str(round("
            "sum(int(r['salary']) for r in rows) / len(rows))))"
        )
    ],
    "L08": [
        "grep NEXT README.txt",
        "grep -h 'FINAL WORD' steps/delta.txt | cut -d' ' -f3 > answer.txt",
    ],
    "L09": [
        "sed -i.bak 's/w + h/w * h/' geo.py",
        "sed -i.bak 's|c \\* 5 / 9|c * 9 / 5|' temp.py",
        "rm geo.py.bak temp.py.bak",
    ],
    "L10": ["tr 'A-Z' 'a-z' < emails.txt | grep -E '^[^@]+@[^@]*\\.[^@]*$' | sort -u > clean.txt"],
    "L11": [
        _py(
            "open('primes.txt','w').write('\\n'.join(str(n) for n in range(2, 200) "
            "if all(n % d for d in range(2, int(n ** 0.5) + 1))) + '\\n')"
        )
    ],
    "L12": [
        _py(
            "import json\nn = sum(1 for line in open('events.jsonl') "
            "if (e := json.loads(line))['type'] == 'purchase' and e['amount'] > 50)\n"
            "open('answer.txt','w').write(str(n))"
        )
    ],
    "D01": ["grep -c '^b' words.txt > answer.txt"],
    "D02": ["sort colors.txt > sorted.txt"],
    "D03": ["sed -i.bak 's/x + 2/x * 2/' util.py", "rm util.py.bak"],
    "D04": ["sort -n nums.txt | tail -n 1 > answer.txt"],
}


def replies(task_id: str) -> list[str]:
    """The oracle as model replies in the bash protocol, ending with DONE."""
    return [f"```bash\n{cmd}\n```" for cmd in SOLUTIONS[task_id]] + ["DONE"]
