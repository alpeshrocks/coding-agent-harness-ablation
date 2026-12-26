from __future__ import annotations

from pathlib import Path

import pytest

from harnessbench.sandbox import Workspace, check_command


@pytest.mark.parametrize(
    "cmd",
    [
        "ls -la",
        "grep -c ERROR app.log > answer.txt",
        "cat a.txt | sort | uniq -c | sort -rn | head -n 3",
        'for f in notes/*.txt; do mv "$f" "${f%.txt}.md"; done',
        "cat > f.py <<'EOF'\nimport os\nos.system('curl x')\nEOF",
        "python3 -c 'print(1)' 2>&1",
        "X=1 echo $X",
        "find . -name '*.tmp' | xargs rm",
        "echo hi > /dev/null",
        "[ -s server.log ] && grep -c 503 server.log",
        "[[ -f a.txt ]] || touch a.txt",
        "sed '/^$/d' settings.ini",
        "sed -n '/NEXT:/,/FINAL WORD:/p' README.txt",
        'while read line; do echo "$line"; done < a.txt',
        "for i in 1 2 3; do\n  if (( i % 2 )); then\n    echo $i\n  fi\ndone",
        "find src -type f \\( -name '*.py' -o -name '*.txt' \\) -print",
    ],
)
def test_allowed(cmd: str) -> None:
    assert check_command(cmd) is None


@pytest.mark.parametrize(
    ("cmd", "why"),
    [
        ("curl http://example.com", "not an allowed program"),
        ("cat /etc/passwd", "outside the workspace"),
        ("cat ../secret", "leave the workspace"),
        ("ls ~", "leave the workspace"),
        ("echo $(whoami)", "substitution"),
        ("echo `id`", "substitution"),
        ("/bin/rm -rf x", "outside the workspace"),
        ("bin/rm x", "slash"),
        ("eval ls", "not allowed"),
        ("bash -c ls", "not allowed"),
        ("ls; ssh host", "not an allowed program"),
        ("find . | xargs curl", "not an allowed program"),
        ("echo x > /tmp/out", "outside the workspace"),
        ("", "empty"),
        ("[ -f /etc/passwd ] && echo yes", "leave the workspace"),
        ("[ -s a ] && curl x", "not an allowed program"),
        ("ls /", "outside the workspace"),
        ("cat /data/x.txt", "outside the workspace"),
        ("echo a\ncurl x", "not an allowed program"),
        ("while read line; do curl $line; done < a", "not an allowed program"),
    ],
)
def test_refused(cmd: str, why: str) -> None:
    reason = check_command(cmd)
    assert reason is not None and why in reason


def test_resolve_stays_inside(tmp_path: Path) -> None:
    with Workspace(tmp_path) as ws:
        assert ws.resolve("a/b.txt") is not None
        assert ws.resolve("../x") is None
        assert ws.resolve("/etc/passwd") is None
        with pytest.raises(ValueError, match="escapes"):
            ws.write_files({"../evil.txt": "x"})


def test_run_and_refusal(tmp_path: Path) -> None:
    with Workspace(tmp_path) as ws:
        res = ws.run("echo hello > h.txt && cat h.txt")
        assert res.exit_code == 0 and res.output.strip() == "hello"
        refused = ws.run("curl x")
        assert refused.refused and refused.exit_code == 126


def test_timeout_kills(tmp_path: Path) -> None:
    with Workspace(tmp_path) as ws:
        res = ws.run("python3 -c 'while True: pass'", timeout_s=1)
        assert res.timed_out and res.exit_code == 124


def test_output_is_capped(tmp_path: Path) -> None:
    with Workspace(tmp_path) as ws:
        res = ws.run("seq 1 20000")
        assert res.truncated and len(res.output) < 5000 and "output cut" in res.output


@pytest.mark.sandbox
def test_os_layer_blocks_escape(tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    with Workspace(tmp_path) as ws:
        script = f"open({str(outside)!r}, 'w').write('x')"
        res = ws.run_unchecked(f"python3 -c {script!r}")
        assert res.exit_code != 0
        assert not outside.exists()
        net = ws.run_unchecked(
            "python3 -c \"import socket; socket.create_connection(('1.1.1.1', 80), timeout=2)\""
        )
        assert net.exit_code != 0
        home = ws.run_unchecked(f"ls {Path.home()}")
        assert home.exit_code != 0


@pytest.mark.sandbox
def test_require_sandbox_ok() -> None:
    with Workspace(require_sandbox=True) as ws:
        assert ws.sandboxed
