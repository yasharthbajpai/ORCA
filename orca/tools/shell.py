"""The bash tool. Runs with cwd pinned to the session root, and always
requires confirmation unless the session was started with --yolo."""

from __future__ import annotations

import subprocess
from pathlib import Path

from orca.tools.fs import ToolResult


def bash(root: Path, command: str, *, timeout: int = 30) -> ToolResult:
    try:
        proc = subprocess.run(
            command,
            shell=True,
            cwd=root,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return ToolResult(False, f"Command timed out after {timeout}s.", needs_confirmation=True)

    output = proc.stdout
    if proc.stderr:
        output += f"\n[stderr]\n{proc.stderr}"
    output += f"\n[exit code {proc.returncode}]"

    return ToolResult(proc.returncode == 0, output.strip(), needs_confirmation=True)
