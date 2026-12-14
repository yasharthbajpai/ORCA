"""Filesystem tools: read_file, write_file, edit_file, list_dir.

Every path argument is resolved and sandboxed to the session root — a tool
call that tries to escape it (via `..`, a symlink, or an absolute path
outside the root) is rejected before any I/O happens.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


class PathEscapeError(Exception):
    def __init__(self, requested: str, root: Path):
        super().__init__(f"Path '{requested}' resolves outside the session root '{root}'.")
        self.requested = requested
        self.root = root


@dataclass
class ToolResult:
    ok: bool
    output: str
    needs_confirmation: bool = False


def resolve_in_sandbox(root: Path, path_str: str) -> Path:
    root = root.resolve()
    candidate = (root / path_str).resolve() if not Path(path_str).is_absolute() else Path(path_str).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        raise PathEscapeError(path_str, root) from None
    return candidate


def read_file(root: Path, path: str, *, max_bytes: int = 200_000) -> ToolResult:
    try:
        target = resolve_in_sandbox(root, path)
    except PathEscapeError as exc:
        return ToolResult(False, str(exc))

    if not target.exists():
        return ToolResult(False, f"File not found: {path}")
    if not target.is_file():
        return ToolResult(False, f"Not a file: {path}")

    data = target.read_bytes()[: max_bytes + 1]
    truncated = len(data) > max_bytes
    text = data[:max_bytes].decode(errors="replace")
    if truncated:
        text += f"\n... [truncated, file exceeds {max_bytes} bytes]"
    return ToolResult(True, text)


def write_file(root: Path, path: str, content: str) -> ToolResult:
    try:
        target = resolve_in_sandbox(root, path)
    except PathEscapeError as exc:
        return ToolResult(False, str(exc))

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content)
    return ToolResult(True, f"Wrote {len(content)} bytes to {path}", needs_confirmation=True)


def edit_file(root: Path, path: str, old_string: str, new_string: str) -> ToolResult:
    """Exact-string replace, failing loudly on zero or multiple matches so
    the model can't silently edit the wrong spot."""
    try:
        target = resolve_in_sandbox(root, path)
    except PathEscapeError as exc:
        return ToolResult(False, str(exc))

    if not target.exists():
        return ToolResult(False, f"File not found: {path}")

    text = target.read_text()
    count = text.count(old_string)
    if count == 0:
        return ToolResult(False, "old_string not found in file — no changes made.")
    if count > 1:
        return ToolResult(
            False,
            f"old_string is not unique ({count} occurrences) — provide more context to disambiguate.",
        )

    target.write_text(text.replace(old_string, new_string, 1))
    return ToolResult(True, f"Edited {path}", needs_confirmation=True)


def list_dir(root: Path, path: str = ".") -> ToolResult:
    try:
        target = resolve_in_sandbox(root, path)
    except PathEscapeError as exc:
        return ToolResult(False, str(exc))

    if not target.exists():
        return ToolResult(False, f"Directory not found: {path}")
    if not target.is_dir():
        return ToolResult(False, f"Not a directory: {path}")

    entries = sorted(target.iterdir(), key=lambda p: (p.is_file(), p.name))
    lines = [f"{'d' if p.is_dir() else 'f'}  {p.name}" for p in entries]
    return ToolResult(True, "\n".join(lines) if lines else "(empty)")
