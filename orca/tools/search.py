"""The grep tool: shells out to ripgrep (`rg`), sandboxed to the session root."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from orca.tools.fs import PathEscapeError, ToolResult, resolve_in_sandbox


def grep(root: Path, pattern: str, path: str = ".", *, max_results: int = 200) -> ToolResult:
    try:
        target = resolve_in_sandbox(root, path)
    except PathEscapeError as exc:
        return ToolResult(False, str(exc))

    rg_bin = shutil.which("rg")
    if not rg_bin:
        return ToolResult(False, "`rg` (ripgrep) is not installed. Install it with `brew install ripgrep`.")

    try:
        proc = subprocess.run(
            [rg_bin, "--line-number", "--no-heading", "--max-count", "50", pattern, str(target)],
            capture_output=True,
            text=True,
            timeout=15,
            cwd=root,
        )
    except subprocess.TimeoutExpired:
        return ToolResult(False, "grep timed out after 15s.")

    if proc.returncode not in (0, 1):
        return ToolResult(False, f"rg failed: {proc.stderr.strip()}")

    lines = proc.stdout.splitlines()[:max_results]
    if not lines:
        return ToolResult(True, "(no matches)")
    return ToolResult(True, "\n".join(lines))
