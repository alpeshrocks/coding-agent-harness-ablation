"""Confined execution of model-issued commands.

Three layers, any one of which stops a command:

1. A static check on the command text: only allowlisted programs may appear in command
   position, program names may not contain a slash, and command substitution, `eval`,
   `source` and path traversal out of the workspace are refused.
2. The command runs with a PATH that holds only links to the allowlisted programs, an
   empty environment, the workspace as HOME and working directory, and a timeout that
   kills the whole process group.
3. On macOS it runs under `sandbox-exec` with a profile that denies network access, all
   writes outside the workspace and all reads under /Users.

Real-model runs refuse to start when layer 3 is missing, so on Linux only the scripted
agents used in tests run commands, and those commands are written by the test author.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import signal
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

SANDBOX_EXEC = Path("/usr/bin/sandbox-exec")

ALLOWED = [
    "awk",
    "basename",
    "cat",
    "comm",
    "cp",
    "cut",
    "date",
    "diff",
    "dirname",
    "echo",
    "env",
    "expr",
    "false",
    "find",
    "grep",
    "head",
    "jq",
    "ls",
    "mkdir",
    "mv",
    "nl",
    "paste",
    "printf",
    "python3",
    "realpath",
    "rm",
    "rmdir",
    "sed",
    "seq",
    "sort",
    "split",
    "stat",
    "tac",
    "tail",
    "tee",
    "test",
    "touch",
    "tr",
    "true",
    "uniq",
    "wc",
    "xargs",
    "du",
    "python",
]

ALIASES = {"python": "python3"}
TOOL_SEARCH = "/usr/bin:/bin:/opt/homebrew/bin:/usr/local/bin"
PY_SEARCH = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"

SHELL_WORDS = {
    "if",
    "then",
    "else",
    "elif",
    "fi",
    "for",
    "while",
    "until",
    "do",
    "done",
    "in",
    "case",
    "esac",
    "!",
    "{",
    "}",
    "[",
    "]",
    "[[",
    "]]",
    "cd",
    "pwd",
    "export",
    "set",
    "unset",
    "read",
    "local",
    "return",
    "break",
    "continue",
    "shift",
}
TAKES_ARGS = {"read", "export", "local", "unset", "set", "cd", "shift", "return"}
PATH_LIKE = re.compile(r"/[\w.+@%=-]*(/[\w.+@%=-]*)*/?")


def _is_outside_path(tok: str) -> bool:
    """An absolute filesystem path, as opposed to a sed or awk script such as /^$/d."""
    return tok != "/dev/null" and bool(PATH_LIKE.fullmatch(tok))


FORBIDDEN = {"eval", "exec", "source", ".", "sudo", "bash", "sh", "zsh", "command", "builtin"}
SEPARATORS = {"|", "||", "&&", ";", "&", "(", ")", "\n", ";;"}
OUTPUT_CAP = 4000


@dataclass(frozen=True)
class CommandResult:
    exit_code: int
    output: str
    refused: str | None = None
    timed_out: bool = False
    truncated: bool = False


def sandbox_available() -> bool:
    return SANDBOX_EXEC.exists()


def _strip_heredocs(command: str) -> str:
    """Remove heredoc bodies so their text is not mistaken for commands."""
    lines = command.split("\n")
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        out.append(line)
        m = re.search(r"<<-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1", line)
        i += 1
        if m:
            tag = m.group(2)
            while i < len(lines) and lines[i].strip() != tag:
                i += 1
            i += 1
    return "\n".join(out)


def check_command(command: str) -> str | None:
    """Return a reason the command is refused, or None when it may run."""
    if not command.strip():
        return "empty command"
    text = _strip_heredocs(command)
    if "`" in text or "$(" in text or "<(" in text or ">(" in text:
        return "command substitution is not allowed"
    # find's escaped parentheses are arguments, not subshells.
    text = text.replace("\\(", " _lparen_ ").replace("\\)", " _rparen_ ")
    # Arithmetic (( ... )) holds operators, not programs; newlines separate commands.
    text = text.replace("((", " _arith_ ").replace("))", " _arith_ ").replace("\n", " ; ")
    try:
        lexer = shlex.shlex(text, posix=True, punctuation_chars=";&|()<>")
        lexer.whitespace = " \t\r"
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError as exc:
        return f"could not parse the command: {exc}"
    expect_command = True
    skip_next = False
    loop_header = False
    in_test = ""
    for tok in tokens:
        if in_test:
            if tok == in_test:
                in_test = ""
            elif _is_outside_path(tok):
                return "paths may not leave the workspace"
            continue
        if expect_command and tok in {"[", "[[", "_arith_"}:
            in_test = {"[": "]", "[[": "]]"}.get(tok, "_arith_")
            continue
        if loop_header:
            if tok in SEPARATORS or tok == "do":
                loop_header = False
                expect_command = True
            elif _is_outside_path(tok) or ".." in Path(tok).parts:
                return "paths may not leave the workspace"
            continue
        if expect_command and tok in {"for", "case", "select"}:
            loop_header = True
            continue
        if skip_next:
            skip_next = False
            if _is_outside_path(tok):
                return f"absolute path {tok} is outside the workspace"
            continue
        if tok in SEPARATORS or tok == "\n":
            expect_command = True
            continue
        if set(tok) <= set("<>&0123456789") and any(c in tok for c in "<>"):
            skip_next = not tok.endswith("&")
            continue
        if ".." in Path(tok).parts:
            return "paths may not leave the workspace"
        if _is_outside_path(tok):
            return f"absolute path {tok} is outside the workspace"
        if tok.startswith("~"):
            return "paths may not leave the workspace"
        if expect_command:
            if "=" in tok and not tok.startswith("=") and tok.split("=", 1)[0].isidentifier():
                continue
            if tok in SHELL_WORDS:
                # Builtins such as read and export take names, not programs.
                expect_command = tok not in TAKES_ARGS
                continue
            if tok in FORBIDDEN:
                return f"{tok} is not allowed"
            if "/" in tok:
                return "program names may not contain a slash"
            if tok not in ALLOWED:
                return f"{tok} is not an allowed program; allowed: {' '.join(ALLOWED)}"
            expect_command = False
            if tok in {"xargs", "env"}:
                expect_command = True
    return None


def _profile(workspace: Path) -> str:
    ws = str(workspace)
    return (
        "(version 1)\n(allow default)\n(deny network*)\n(deny file-write*)\n"
        f'(allow file-write* (subpath "{ws}") (literal "/dev/null") (regex #"^/dev/fd/"))\n'
        '(deny file-read* (subpath "/Users"))\n'
    )


class Workspace:
    """A temporary directory the agent owns, plus the bin directory of allowed programs."""

    def __init__(self, base: Path | None = None, *, require_sandbox: bool = False) -> None:
        if require_sandbox and not sandbox_available():
            raise RuntimeError("sandbox-exec is required for model-issued commands")
        root = Path(tempfile.mkdtemp(prefix="hb-", dir=base)).resolve()
        self.root = root
        self.path = root / "work"
        self.path.mkdir()
        self._bin = root / "bin"
        self._bin.mkdir()
        for name in ALLOWED:
            target = ALIASES.get(name, name)
            # A real interpreter first: the macOS /usr/bin/python3 shim breaks when renamed.
            order = PY_SEARCH if target == "python3" else TOOL_SEARCH
            real = shutil.which(target, path=order)
            if real:
                (self._bin / name).symlink_to(Path(real).resolve())
        self._profile = root / "profile.sb"
        self._profile.write_text(_profile(self.path))
        self.sandboxed = sandbox_available()

    def write_files(self, files: dict[str, str]) -> None:
        for rel, content in files.items():
            target = self.resolve(rel)
            if target is None:
                raise ValueError(f"setup path escapes the workspace: {rel}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content)

    def resolve(self, rel: str) -> Path | None:
        """Map a model-supplied path into the workspace, or None if it would leave it."""
        p = (self.path / rel).resolve()
        if p == self.path or self.path in p.parents:
            return p
        return None

    def run(self, command: str, timeout_s: float = 10.0) -> CommandResult:
        reason = check_command(command)
        if reason:
            return CommandResult(exit_code=126, output="", refused=reason)
        return self.run_unchecked(command, timeout_s)

    def run_unchecked(self, command: str, timeout_s: float = 10.0) -> CommandResult:
        """Run trusted text (verifier scripts) with layers 2 and 3 but without layer 1."""
        env = {
            "PATH": str(self._bin),
            "HOME": str(self.path),
            "LC_ALL": "C",
            "PYTHONDONTWRITEBYTECODE": "1",
            "TMPDIR": str(self.path),
        }
        argv = ["/bin/bash", "--noprofile", "--norc", "-c", command]
        if self.sandboxed:
            argv = [str(SANDBOX_EXEC), "-f", str(self._profile), *argv]
        proc = subprocess.Popen(  # noqa: S603  (argument vector, no shell interpolation)
            argv,
            cwd=self.path,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        timed_out = False
        try:
            raw, _ = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(proc.pid, signal.SIGKILL)
            raw, _ = proc.communicate()
        text = raw.decode("utf-8", errors="replace")
        truncated = len(text) > OUTPUT_CAP
        if truncated:
            text = (
                text[: OUTPUT_CAP * 3 // 5] + "\n[... output cut ...]\n" + text[-OUTPUT_CAP // 3 :]
            )
        code = 124 if timed_out else proc.returncode
        return CommandResult(exit_code=code, output=text, timed_out=timed_out, truncated=truncated)

    def run_python(self, rel: str, timeout_s: float = 10.0) -> CommandResult:
        if self.resolve(rel) is None:
            return CommandResult(exit_code=126, output="", refused="path leaves the workspace")
        return self.run_unchecked(f"python3 -I {shlex.quote(rel)}", timeout_s)

    def cleanup(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def __enter__(self) -> Workspace:
        return self

    def __exit__(self, *_: object) -> None:
        self.cleanup()
