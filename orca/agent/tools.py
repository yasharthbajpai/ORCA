"""Orca's tools — the same six a Claude Code session has: Read, Write, Edit,
Bash, Glob and Grep.

They run on your machine, sandboxed to the session root. Every provider sees
the same provider-neutral specs (`TOOL_SPECS`); each adapter translates them
into its own wire format.

The executor works on *real* values. The agent loop restores any privacy
placeholders in the model's input first, and masks the output afterwards.
"""

from __future__ import annotations

import difflib
import fnmatch
import os
import re
import shlex
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from orca.privacy.gateway import PrivacyGateway
from orca.tools import shell
from orca.tools.fs import PathEscapeError, resolve_in_sandbox

MUTATING_TOOLS = {"Write", "Edit", "Bash"}
MAX_READ_LINES = 2000
MAX_LINE_CHARS = 2000
MAX_OUTPUT_CHARS = 30_000
MAX_GREP_LINES = 250
_SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", ".mypy_cache", ".pytest_cache", "dist", "build"}

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "Read",
        "description": (
            "Read a file from the project. Returns numbered lines. Use offset and limit "
            "to page through large files. Files that hold secrets are never sent: for an "
            "env file you get variable names only."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Path relative to the project root."},
                "offset": {"type": "integer", "description": "1-based line to start from."},
                "limit": {"type": "integer", "description": "Max number of lines to read."},
            },
            "required": ["file_path"],
        },
    },
    {
        "name": "Write",
        "description": "Create or overwrite a file. Needs the user's approval.",
        "input_schema": {
            "type": "object",
            "properties": {"file_path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["file_path", "content"],
        },
    },
    {
        "name": "Edit",
        "description": (
            "Replace an exact string in a file. old_string must match exactly once unless "
            "replace_all is true. Needs the user's approval."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string"},
                "old_string": {"type": "string"},
                "new_string": {"type": "string"},
                "replace_all": {"type": "boolean"},
            },
            "required": ["file_path", "old_string", "new_string"],
        },
    },
    {
        "name": "Bash",
        "description": (
            "Run a shell command in the project root. Needs the user's approval. "
            "Each call is a fresh shell, so don't rely on an earlier cd or export."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "description": {"type": "string", "description": "Short, human-readable summary of what this does."},
                "timeout": {"type": "integer", "description": "Seconds, default 120, max 600."},
            },
            "required": ["command"],
        },
    },
    {
        "name": "Glob",
        "description": "Find files by glob pattern, e.g. 'src/**/*.py'. Newest first.",
        "input_schema": {
            "type": "object",
            "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}},
            "required": ["pattern"],
        },
    },
    {
        "name": "Grep",
        "description": "Search file contents with a regular expression.",
        "input_schema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string"},
                "path": {"type": "string", "description": "Directory or file to search. Default: project root."},
                "glob": {"type": "string", "description": "Only search files matching this glob, e.g. '*.py'."},
                "output_mode": {
                    "type": "string",
                    "enum": ["content", "files_with_matches", "count"],
                    "description": "Default: content.",
                },
                "case_insensitive": {"type": "boolean"},
            },
            "required": ["pattern"],
        },
    },
]
_SPEC_BY_NAME = {s["name"]: s for s in TOOL_SPECS}

_JSON_TYPES = {"string": str, "integer": int, "boolean": bool, "object": dict, "array": list}


@dataclass
class ToolOutcome:
    ok: bool
    output: str                      # real output; the loop masks it before the model sees it
    summary: str = ""                # one short line for the dive view
    withheld: bool = False           # a local-only file was kept home
    hide_output_from_model: bool = False
    diff: str = ""                   # unified diff of an Edit, for the dive view


def is_mutating(name: str) -> bool:
    return name in MUTATING_TOOLS


def validate_input(name: str, data: Any) -> str | None:
    """Return an error message if `data` doesn't fit the tool's schema."""
    spec = _SPEC_BY_NAME.get(name)
    if spec is None:
        return f"Unknown tool: {name}"
    if not isinstance(data, dict):
        return "Tool input must be a JSON object."
    schema = spec["input_schema"]
    for key in schema.get("required", []):
        if key not in data:
            return f"Missing required field '{key}'."
    for key, value in data.items():
        prop = schema["properties"].get(key)
        if prop is None:
            continue
        expected = _JSON_TYPES.get(prop.get("type", ""))
        if expected and (not isinstance(value, expected) or (expected is int and isinstance(value, bool))):
            return f"Field '{key}' must be {prop['type']}."
        if "enum" in prop and value not in prop["enum"]:
            return f"Field '{key}' must be one of {prop['enum']}."
    return None


def _cap(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated, {len(text) - limit} more characters]"


class ToolExecutor:
    def __init__(self, root: Path, gateway: PrivacyGateway) -> None:
        self.root = root.resolve()
        self.gateway = gateway

    # --- presentation helpers (UI) ---------------------------------------

    def _rel(self, file_path: str) -> str:
        try:
            return str(resolve_in_sandbox(self.root, file_path).relative_to(self.root))
        except (PathEscapeError, ValueError):
            return file_path

    def describe(self, name: str, data: dict[str, Any]) -> str:
        """The `Read(orca/config.py)`-style label."""
        if name in ("Read", "Write", "Edit"):
            return self._rel(str(data.get("file_path", "")))
        if name == "Bash":
            text = str(data.get("description") or data.get("command", ""))
            return text if len(text) <= 70 else text[:67] + "..."
        if name in ("Glob", "Grep"):
            return f'"{data.get("pattern", "")}"'
        return ""

    def preview(self, name: str, data: dict[str, Any]) -> str:
        """What the permission prompt shows: a diff, the new file, or the command."""
        if name == "Bash":
            return str(data.get("command", ""))
        try:
            target = resolve_in_sandbox(self.root, str(data.get("file_path", "")))
        except PathEscapeError as exc:
            return str(exc)
        if name == "Edit":
            old = target.read_text(errors="replace") if target.is_file() else ""
            new = old.replace(str(data["old_string"]), str(data["new_string"]), -1 if data.get("replace_all") else 1)
            diff = difflib.unified_diff(
                old.splitlines(), new.splitlines(), fromfile=self._rel(str(target)), tofile=self._rel(str(target)), lineterm="", n=2
            )
            return "\n".join(diff) or "(no change)"
        if name == "Write":
            content = str(data.get("content", ""))
            head = "\n".join(content.splitlines()[:25])
            more = len(content.splitlines()) - 25
            kind = "overwrite" if target.exists() else "new file"
            return f"[{kind}, {len(content.splitlines())} lines]\n{head}" + (f"\n... {more} more lines" if more > 0 else "")
        return ""

    def touches_local_only(self, command: str) -> bool:
        try:
            tokens = shlex.split(command)
        except ValueError:
            tokens = command.split()
        return any(not t.startswith("-") and self.gateway.is_local_only(t) for t in tokens)

    # --- execution --------------------------------------------------------

    def execute(self, name: str, data: dict[str, Any]) -> ToolOutcome:
        error = validate_input(name, data)
        if error:
            return ToolOutcome(False, error, "bad input")
        try:
            return getattr(self, f"_{name.lower()}")(**data)
        except PathEscapeError as exc:
            return ToolOutcome(False, str(exc), "outside project")
        except OSError as exc:
            return ToolOutcome(False, f"{exc.__class__.__name__}: {exc}", "error")

    def _read(self, file_path: str, offset: int = 1, limit: int = MAX_READ_LINES) -> ToolOutcome:
        target = resolve_in_sandbox(self.root, file_path)
        if not target.exists():
            return ToolOutcome(False, f"File not found: {file_path}", "not found")
        if not target.is_file():
            return ToolOutcome(False, f"Not a file: {file_path} (use Glob or Bash ls)", "not a file")

        if self.gateway.is_local_only(target):
            self.gateway.note_withheld(target)
            if target.name.startswith(".env") or target.suffix == ".env":
                names = self.gateway.env_names_only(target.read_text(errors="replace"))
                count = len(names.splitlines())
                return ToolOutcome(True, names, f"local-only · {count} names", withheld=True)
            return ToolOutcome(
                True,
                "[contents withheld: this file holds secrets and stays on the user's machine]",
                "local-only · stayed home",
                withheld=True,
            )

        data = target.read_bytes()
        if b"\x00" in data[:4096]:
            return ToolOutcome(False, f"{file_path} looks like a binary file.", "binary")
        lines = data.decode(errors="replace").splitlines()
        start = max(offset, 1) - 1
        end = start + max(min(limit, MAX_READ_LINES), 1)
        chunk = lines[start:end]
        numbered = "\n".join(
            f"{i:>6}\t{(line if len(line) <= MAX_LINE_CHARS else line[:MAX_LINE_CHARS] + '...')}"
            for i, line in enumerate(chunk, start=start + 1)
        )
        if not chunk:
            numbered = "(empty file)" if not lines else f"(offset {offset} is past the end; file has {len(lines)} lines)"
        elif end < len(lines):
            numbered += f"\n... [{len(lines) - end} more lines; use offset={end + 1} to continue]"
        return ToolOutcome(True, _cap(numbered), f"{len(chunk)} lines")

    def _write(self, file_path: str, content: str) -> ToolOutcome:
        target = resolve_in_sandbox(self.root, file_path)
        existed = target.exists()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
        n = len(content.splitlines())
        return ToolOutcome(True, f"{'Overwrote' if existed else 'Created'} {file_path} ({n} lines).", f"{n} lines written")

    def _edit(self, file_path: str, old_string: str, new_string: str, replace_all: bool = False) -> ToolOutcome:
        target = resolve_in_sandbox(self.root, file_path)
        if not target.is_file():
            return ToolOutcome(False, f"File not found: {file_path}", "not found")
        if old_string == new_string:
            return ToolOutcome(False, "old_string and new_string are identical.", "no change")
        text = target.read_text()
        count = text.count(old_string)
        if count == 0:
            return ToolOutcome(False, "old_string not found in the file — nothing changed.", "no match")
        if count > 1 and not replace_all:
            return ToolOutcome(
                False,
                f"old_string appears {count} times. Add surrounding context to make it unique, or set replace_all.",
                f"{count} matches",
            )
        new_text = text.replace(old_string, new_string) if replace_all else text.replace(old_string, new_string, 1)
        target.write_text(new_text)
        rel = self._rel(file_path)
        diff = "\n".join(
            difflib.unified_diff(text.splitlines(), new_text.splitlines(), fromfile=rel, tofile=rel, lineterm="", n=1)
        )
        return ToolOutcome(True, f"Edited {file_path}.", f"{count if replace_all else 1} replacement(s)", diff=diff)

    def _bash(self, command: str, description: str = "", timeout: int = 120) -> ToolOutcome:
        touched = self.touches_local_only(command)
        result = shell.bash(self.root, command, timeout=max(1, min(timeout, 600)))
        status = "ok" if result.ok else "failed"
        out = _cap(result.output)
        if touched:
            self.gateway.note_withheld(f"bash:{command}")
            return ToolOutcome(
                result.ok, out, f"{status} · touched a local-only file, output stayed home",
                withheld=True, hide_output_from_model=True,
            )
        return ToolOutcome(result.ok, out, status)

    def _glob(self, pattern: str, path: str = ".") -> ToolOutcome:
        base = resolve_in_sandbox(self.root, path)
        if not base.is_dir():
            return ToolOutcome(False, f"Not a directory: {path}", "not a directory")
        matches: list[Path] = []
        for p in base.glob(pattern):
            if any(part in _SKIP_DIRS for part in p.relative_to(base).parts):
                continue
            if p.is_file():
                matches.append(p)
        matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        shown = [str(p.relative_to(self.root)) for p in matches[:250]]
        if not shown:
            return ToolOutcome(True, "(no files matched)", "0 files")
        extra = f"\n... {len(matches) - 250} more" if len(matches) > 250 else ""
        return ToolOutcome(True, "\n".join(shown) + extra, f"{len(matches)} files")

    def _grep(
        self,
        pattern: str,
        path: str = ".",
        glob: str = "",
        output_mode: str = "content",
        case_insensitive: bool = False,
    ) -> ToolOutcome:
        base = resolve_in_sandbox(self.root, path)
        try:
            rx = re.compile(pattern, re.IGNORECASE if case_insensitive else 0)
        except re.error as exc:
            return ToolOutcome(False, f"Invalid regex: {exc}", "bad regex")

        hits: list[tuple[str, int, str]] = []
        withheld = 0
        for file in self._iter_files(base, glob):
            if self.gateway.is_local_only(file):
                withheld += 1
                self.gateway.note_withheld(file)
                continue
            try:
                if file.stat().st_size > 1_000_000:
                    continue
                text = file.read_text(errors="strict")
            except (UnicodeDecodeError, OSError):
                continue
            rel = str(file.relative_to(self.root))
            for n, line in enumerate(text.splitlines(), start=1):
                if rx.search(line):
                    hits.append((rel, n, line.strip()[:300]))
        note = f" · {withheld} skipped (local-only)" if withheld else ""
        if not hits:
            return ToolOutcome(True, "(no matches)", f"0 matches{note}", withheld=bool(withheld))

        if output_mode == "files_with_matches":
            files = sorted({h[0] for h in hits})
            return ToolOutcome(True, "\n".join(files), f"{len(files)} files{note}", withheld=bool(withheld))
        if output_mode == "count":
            counts: dict[str, int] = {}
            for rel, _, _ in hits:
                counts[rel] = counts.get(rel, 0) + 1
            return ToolOutcome(
                True, "\n".join(f"{f}:{c}" for f, c in sorted(counts.items())), f"{len(hits)} matches{note}", withheld=bool(withheld)
            )
        lines = [f"{rel}:{n}:{line}" for rel, n, line in hits[:MAX_GREP_LINES]]
        if len(hits) > MAX_GREP_LINES:
            lines.append(f"... {len(hits) - MAX_GREP_LINES} more matches")
        return ToolOutcome(True, "\n".join(lines), f"{len(hits)} matches{note}", withheld=bool(withheld))

    def _iter_files(self, base: Path, glob: str):
        if base.is_file():
            yield base
            return
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
            for fn in sorted(filenames):
                if glob and not fnmatch.fnmatch(fn, glob):
                    continue
                yield Path(dirpath) / fn
