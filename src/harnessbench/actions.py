"""Turn a model reply into an action, and carry out typed-tool actions in the workspace.

Parsing is lenient in the same way for every harness, so small models are not failed for
missing a code fence: a bare one-line command or a bare JSON object is accepted too.
Errors the model must act on come back as observation text, never as exceptions.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from harnessbench.sandbox import OUTPUT_CAP, Workspace

FENCE = re.compile(r"```([A-Za-z0-9_+-]*)[ \t]*\n(.*?)```", re.DOTALL)
DONE = re.compile(r"(?<![A-Za-z])DONE(?![A-Za-z])")
TOOLS = ("list_files", "read_file", "write_file", "replace_in_file", "grep", "run_python", "finish")


@dataclass(frozen=True)
class Action:
    kind: str  # command | tool | finish | invalid
    command: str = ""
    tool: str = ""
    args: dict[str, Any] = field(default_factory=dict)
    finish_after: bool = False
    error: str = ""


def parse_bash(reply: str) -> Action:
    blocks = [(lang.lower(), body) for lang, body in FENCE.findall(reply)]
    cmds = [body.strip() for lang, body in blocks if lang not in {"json", "plan", "text", "python"}]
    cmds = [c for c in cmds if c]
    says_done = bool(DONE.search(FENCE.sub("", reply)))
    if cmds:
        cmd = cmds[0]
        if cmd.strip() == "DONE":
            return Action("finish")
        return Action("command", command=cmd, finish_after=says_done)
    if says_done:
        return Action("finish")
    stripped = reply.strip().strip("`").strip()
    if stripped and "\n" not in stripped and len(stripped) < 300:
        return Action("command", command=stripped.removeprefix("$ ").strip())
    return Action(
        "invalid", error="no command found; put one command in a ```bash block or reply DONE"
    )


def _first_json_object(text: str) -> str | None:
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]
        start = text.find("{", start + 1)
    return None


def parse_tool(reply: str) -> Action:
    blocks = [body for lang, body in FENCE.findall(reply) if lang.lower() in {"json", ""}]
    candidates = [*blocks, reply]
    for text in candidates:
        raw = _first_json_object(text)
        if raw is None:
            continue
        try:
            obj = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue
        name = obj.get("tool") or obj.get("name")
        args = obj.get("args", obj.get("arguments", {}))
        if not isinstance(name, str):
            continue
        if name not in TOOLS:
            return Action("invalid", error=f"unknown tool {name!r}; tools are {', '.join(TOOLS)}")
        if not isinstance(args, dict):
            return Action("invalid", error="args must be a JSON object")
        if name == "finish":
            return Action("finish")
        return Action("tool", tool=name, args=args)
    if DONE.search(reply):
        return Action("finish")
    return Action(
        "invalid", error="no tool call found; reply with one JSON object in a ```json block"
    )


def _cap(text: str) -> str:
    if len(text) <= OUTPUT_CAP:
        return text
    return text[: OUTPUT_CAP * 3 // 5] + "\n[... output cut ...]\n" + text[-OUTPUT_CAP // 3 :]


def _str(args: dict[str, Any], key: str, default: str | None = None) -> str:
    v = args.get(key, default)
    if v is None:
        raise ValueError(f"missing argument {key!r}")
    return v if isinstance(v, str) else json.dumps(v) if not isinstance(v, int | float) else str(v)


def _int(args: dict[str, Any], key: str, default: int) -> int:
    v = args.get(key, default)
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def run_tool(ws: Workspace, tool: str, args: dict[str, Any]) -> str:
    try:
        return _cap(_dispatch(ws, tool, args))
    except ValueError as exc:
        return f"error: {exc}"


def _path(ws: Workspace, args: dict[str, Any], default: str | None = None) -> Path:
    rel = _str(args, "path", default)
    p = ws.resolve(rel)
    if p is None:
        raise ValueError(f"{rel} is outside the working directory")
    return p


def _dispatch(ws: Workspace, tool: str, args: dict[str, Any]) -> str:
    if tool == "list_files":
        root = _path(ws, args, ".")
        if not root.is_dir():
            raise ValueError("not a directory")
        rows = [
            f"{q.relative_to(ws.path)}  {q.stat().st_size} bytes"
            for q in sorted(root.rglob("*"))
            if q.is_file()
        ]
        return "\n".join(rows[:200]) or "(no files)"
    if tool == "read_file":
        p = _path(ws, args)
        if not p.is_file():
            raise ValueError("no such file")
        lines = p.read_text(errors="replace").splitlines()
        start = max(1, _int(args, "start", 1))
        end = min(len(lines), _int(args, "end", start + 199), start + 199)
        body = "\n".join(f"{i}: {lines[i - 1]}" for i in range(start, end + 1))
        return f"{p.name} has {len(lines)} lines\n{body}"
    if tool == "write_file":
        p = _path(ws, args)
        content = _str(args, "content")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        return f"wrote {len(content)} characters to {p.relative_to(ws.path)}"
    if tool == "replace_in_file":
        p = _path(ws, args)
        if not p.is_file():
            raise ValueError("no such file")
        old, new = _str(args, "old"), _str(args, "new", "")
        text = p.read_text()
        n = text.count(old) if old else 0
        if n == 0:
            raise ValueError("old text not found in the file")
        p.write_text(text.replace(old, new))
        return f"replaced {n} occurrence(s)"
    if tool == "grep":
        try:
            rx = re.compile(_str(args, "pattern"))
        except re.error as exc:
            raise ValueError(f"bad regular expression: {exc}") from exc
        root = _path(ws, args, ".")
        files = [root] if root.is_file() else sorted(q for q in root.rglob("*") if q.is_file())
        hits = []
        for q in files:
            if q.stat().st_size > 500_000:
                continue
            for i, line in enumerate(q.read_text(errors="replace").splitlines(), 1):
                if rx.search(line):
                    hits.append(f"{q.relative_to(ws.path)}:{i}:{line}")
        shown = "\n".join(hits[:60])
        return f"{len(hits)} matching lines\n{shown}" if hits else "0 matching lines"
    if tool == "run_python":
        p = _path(ws, args)
        if not p.is_file():
            raise ValueError("no such file")
        res = ws.run_python(str(p.relative_to(ws.path)))
        note = " (timed out)" if res.timed_out else ""
        return f"exit code {res.exit_code}{note}\n{res.output or '(no output)'}"
    raise ValueError(f"unknown tool {tool}")
