"""Twelve small Python repair and implementation tasks, each checked by hidden tests."""

from __future__ import annotations

from harnessbench.tasks.base import Task, pytest_like

HEAD = "import sys\nsys.path.insert(0, '.')\n"
TAIL = "\nprint('ALL PASSED')\n"


def _task(tid: str, prompt: str, files: dict[str, str], tests: str) -> Task:
    return Task(tid, "code", prompt, files, pytest_like(HEAD + tests + TAIL))


def code_tasks() -> list[Task]:
    return [
        _task(
            "C01",
            "mathutil.py has a function total(n) that should return 1 + 2 + ... + n "
            "(and 0 for n = 0). It gives wrong answers. Fix it.",
            {
                "mathutil.py": "def total(n):\n    s = 0\n    for i in range(n):\n        s += i\n    return s\n"
            },
            "from mathutil import total\nassert total(0) == 0\nassert total(1) == 1\n"
            "assert total(10) == 55\nassert total(100) == 5050\n",
        ),
        _task(
            "C02",
            "text.py has is_palindrome(s). It must ignore case and every character that is not "
            "a letter or digit, so 'A man, a plan, a canal: Panama' is a palindrome. Fix it.",
            {"text.py": "def is_palindrome(s):\n    return s == s[::-1]\n"},
            "from text import is_palindrome as p\nassert p('A man, a plan, a canal: Panama')\n"
            "assert p('racecar')\nassert not p('hello')\nassert p('No lemon, no melon')\n"
            "assert p('')\nassert not p('ab1')\n",
        ),
        _task(
            "C03",
            "Create fizz.py with a function fizzbuzz(n) that returns a list of strings for 1..n: "
            "'Fizz' for multiples of 3, 'Buzz' for multiples of 5, 'FizzBuzz' for multiples of "
            "both, otherwise the number as a string.",
            {"README.txt": "Write fizz.py here.\n"},
            "from fizz import fizzbuzz as f\nassert f(1) == ['1']\n"
            "assert f(15)[-1] == 'FizzBuzz'\nassert f(5) == ['1','2','Fizz','4','Buzz']\n"
            "assert len(f(30)) == 30\nassert f(0) == []\n",
        ),
        _task(
            "C04",
            "stats.py has median(xs). It is wrong for lists with an even number of items, where "
            "it must return the mean of the two middle values. Fix it. Inputs may be unsorted.",
            {"stats.py": "def median(xs):\n    xs = sorted(xs)\n    return xs[len(xs) // 2]\n"},
            "from stats import median as m\nassert m([3, 1, 2]) == 2\nassert m([4, 1, 3, 2]) == 2.5\n"
            "assert m([5]) == 5\nassert m([1, 2]) == 1.5\nassert m([10, 0, 7, 3, 5, 1]) == 4.0\n",
        ),
        _task(
            "C05",
            "Create words.py with word_count(text) that returns a dict mapping each lowercased "
            "word to how many times it appears. A word is a run of letters a-z (any case); "
            "everything else separates words.",
            {"sample.txt": "The cat and the hat.\n"},
            "from words import word_count as w\nassert w('The cat and the hat.') == "
            "{'the': 2, 'cat': 1, 'and': 1, 'hat': 1}\nassert w('') == {}\n"
            "assert w('A-b a') == {'a': 2, 'b': 1}\nassert w('x1y') == {'x': 1, 'y': 1}\n",
        ),
        _task(
            "C06",
            "Rename the function calc in shop/core.py to compute_total, and update every place "
            "that uses it so the program still works. Do not keep the old name.",
            {
                "shop/__init__.py": "",
                "shop/core.py": "def calc(prices, tax):\n    return round(sum(prices) * (1 + tax), 2)\n",
                "shop/cli.py": "from shop.core import calc\n\n\ndef run(prices):\n"
                "    return calc(prices, 0.1)\n",
            },
            "import shop.core, shop.cli\nassert shop.core.compute_total([10, 20], 0.5) == 45.0\n"
            "assert not hasattr(shop.core, 'calc')\nassert shop.cli.run([10]) == 11.0\n",
        ),
        _task(
            "C07",
            "dates.py has parse_date(s) for strings like '2026-12-25'. It must return the tuple "
            "(year, month, day) as integers, but it returns them in the wrong order. Fix it.",
            {
                "dates.py": "def parse_date(s):\n    y, m, d = s.split('-')\n"
                "    return (int(y), int(d), int(m))\n"
            },
            "from dates import parse_date as p\nassert p('2026-12-25') == (2026, 12, 25)\n"
            "assert p('1999-01-02') == (1999, 1, 2)\n",
        ),
        _task(
            "C08",
            "Create lists.py with chunk(items, size) that splits a list into consecutive lists of "
            "length size; the last one may be shorter. chunk([1,2,3,4,5], 2) is [[1,2],[3,4],[5]].",
            {"README.txt": "Write lists.py here.\n"},
            "from lists import chunk as c\nassert c([1,2,3,4,5], 2) == [[1,2],[3,4],[5]]\n"
            "assert c([], 3) == []\nassert c([1,2,3], 3) == [[1,2,3]]\n"
            "assert c(list(range(7)), 3) == [[0,1,2],[3,4,5],[6]]\n",
        ),
        _task(
            "C09",
            "calc.py has safe_div(a, b). When b is 0 it must return None instead of raising. "
            "Otherwise it returns a / b. Fix it.",
            {"calc.py": "def safe_div(a, b):\n    return a / b\n"},
            "from calc import safe_div as d\nassert d(1, 0) is None\nassert d(6, 3) == 2\n"
            "assert d(0, 5) == 0\nassert d(-4, 0) is None\n",
        ),
        _task(
            "C10",
            "Create roman.py with to_roman(n) that converts an integer from 1 to 3999 into a "
            "Roman numeral string using subtractive notation (4 is IV, 9 is IX, 40 is XL).",
            {"README.txt": "Write roman.py here.\n"},
            "from roman import to_roman as r\nassert r(1) == 'I'\nassert r(4) == 'IV'\n"
            "assert r(9) == 'IX'\nassert r(14) == 'XIV'\nassert r(40) == 'XL'\n"
            "assert r(1994) == 'MCMXCIV'\nassert r(3999) == 'MMMCMXCIX'\n",
        ),
        _task(
            "C11",
            "nest.py has flatten(items), which should turn any nesting of lists into one flat "
            "list, keeping order. It only removes one level of nesting. Fix it.",
            {
                "nest.py": "def flatten(items):\n    out = []\n    for x in items:\n"
                "        if isinstance(x, list):\n            out.extend(x)\n"
                "        else:\n            out.append(x)\n    return out\n"
            },
            "from nest import flatten as f\nassert f([1, [2, [3, [4]]], 5]) == [1, 2, 3, 4, 5]\n"
            "assert f([]) == []\nassert f([[[]]]) == []\nassert f([1, 2]) == [1, 2]\n",
        ),
        _task(
            "C12",
            "Create rank.py with top_k(counts, k): counts is a dict of name to integer. Return a "
            "list of the k names with the highest counts, highest first; break ties by name in "
            "alphabetical order.",
            {"README.txt": "Write rank.py here.\n"},
            "from rank import top_k as t\nassert t({'a': 3, 'b': 5, 'c': 3}, 2) == ['b', 'a']\n"
            "assert t({'x': 1}, 1) == ['x']\nassert t({'b': 2, 'a': 2, 'c': 9}, 3) == ['c', 'a', 'b']\n"
            "assert t({}, 2) == []\n",
        ),
    ]
