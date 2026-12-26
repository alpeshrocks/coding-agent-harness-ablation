from __future__ import annotations

from pathlib import Path

from harnessbench.actions import parse_bash, parse_tool, run_tool
from harnessbench.sandbox import Workspace


def test_bash_fenced() -> None:
    a = parse_bash("I will count.\n```bash\ngrep -c x f\n```")
    assert a.kind == "command" and a.command == "grep -c x f" and not a.finish_after


def test_bash_done_and_command_together() -> None:
    a = parse_bash("```sh\necho 1 > a\n```\nDONE")
    assert a.kind == "command" and a.finish_after


def test_bash_done_alone() -> None:
    assert parse_bash("All finished. DONE").kind == "finish"
    assert parse_bash("```bash\nDONE\n```").kind == "finish"


def test_bash_bare_line_and_prompt_sign() -> None:
    assert parse_bash("$ ls -la").command == "ls -la"


def test_bash_prose_is_invalid() -> None:
    a = parse_bash("First I would look at the files.\nThen I would think.")
    assert a.kind == "invalid"


def test_bash_word_done_inside_other_word_is_not_finish() -> None:
    assert parse_bash("ABANDONED").kind == "command"


def test_tool_fenced_and_bare() -> None:
    a = parse_tool('```json\n{"tool": "read_file", "args": {"path": "a"}}\n```')
    assert a.kind == "tool" and a.tool == "read_file" and a.args == {"path": "a"}
    b = parse_tool('Sure: {"name": "grep", "arguments": {"pattern": "x"}} ok')
    assert b.kind == "tool" and b.tool == "grep"


def test_tool_finish_unknown_and_garbage() -> None:
    assert parse_tool('{"tool": "finish"}').kind == "finish"
    assert "unknown tool" in parse_tool('{"tool": "bash", "args": {}}').error
    assert parse_tool("no json here").kind == "invalid"
    assert parse_tool('{"tool": "read_file", "args": [1]}').kind == "invalid"


def test_tool_braces_inside_strings() -> None:
    a = parse_tool('{"tool": "write_file", "args": {"path": "a.py", "content": "d = {1: 2}"}}')
    assert a.args["content"] == "d = {1: 2}"


def test_typed_tools_roundtrip(tmp_path: Path) -> None:
    with Workspace(tmp_path) as ws:
        ws.write_files({"src/a.txt": "one\ntwo\nthree\n"})
        assert "src/a.txt" in run_tool(ws, "list_files", {})
        assert "2: two" in run_tool(ws, "read_file", {"path": "src/a.txt", "start": 2, "end": 2})
        assert "wrote" in run_tool(ws, "write_file", {"path": "b/c.py", "content": "print(41 + 1)"})
        assert "42" in run_tool(ws, "run_python", {"path": "b/c.py"})
        assert "1 occurrence" in run_tool(
            ws, "replace_in_file", {"path": "src/a.txt", "old": "two", "new": "2"}
        )
        assert "src/a.txt:2:2" in run_tool(ws, "grep", {"pattern": "^2$"})


def test_typed_tools_errors(tmp_path: Path) -> None:
    with Workspace(tmp_path) as ws:
        assert "outside" in run_tool(ws, "read_file", {"path": "../x"})
        assert "no such file" in run_tool(ws, "read_file", {"path": "nope"})
        assert "missing argument" in run_tool(ws, "write_file", {"path": "x"})
        assert "bad regular expression" in run_tool(ws, "grep", {"pattern": "("})
        ws.write_files({"a": "x"})
        assert "not found" in run_tool(ws, "replace_in_file", {"path": "a", "old": "y", "new": "z"})
