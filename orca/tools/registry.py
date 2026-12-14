"""The live tool registry.

This is the single source of truth for (a) the JSON-schema tool
definitions handed to the local model's chat template, and (b) dispatching
a parsed ToolCall to the actual Python function. The splash screen's
"Tools ● N available" count is read from `len(TOOL_SCHEMAS)` here, not
hardcoded, so it can never drift from what's actually wired up.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from orca.tools import fs, search, shell
from orca.tools.fs import ToolResult

MUTATING_TOOLS = {"write_file", "edit_file", "bash"}

TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file's contents, relative to the session root.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write (overwrite) a file's contents. Requires user confirmation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": (
                "Replace an exact, unique substring in a file. Fails if old_string "
                "isn't found or isn't unique. Requires user confirmation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                },
                "required": ["path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List a directory's contents, relative to the session root.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "default": "."}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": "Search file contents for a pattern using ripgrep.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string", "default": "."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command in the session root. Requires user confirmation.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ask_advisor",
            "description": (
                "Escalate a question, with supporting context, to the cloud advisor "
                "model. The context is masked by the privacy shield before it leaves "
                "the device, and the user is shown what would be sent for approval "
                "first (unless the escalation policy is 'auto')."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "context": {"type": "string"},
                },
                "required": ["question", "context"],
            },
        },
    },
]


@dataclass
class ToolRegistry:
    """Binds tool schemas to callables, sandboxed to `root`.

    `ask_advisor` is deliberately NOT dispatched through `call()` — it
    needs orchestrator-level control (privacy preview + approval) that a
    flat dispatch table can't express, so the orchestrator intercepts that
    tool name before reaching here.
    """

    root: Path

    def schemas(self) -> list[dict]:
        return TOOL_SCHEMAS

    def count(self) -> int:
        return len(TOOL_SCHEMAS)

    def is_mutating(self, tool_name: str) -> bool:
        return tool_name in MUTATING_TOOLS

    def call(self, tool_name: str, arguments: dict) -> ToolResult:
        handler = self._dispatch.get(tool_name)
        if handler is None:
            return ToolResult(False, f"Unknown tool: {tool_name}")
        try:
            return handler(**arguments)
        except TypeError as exc:
            return ToolResult(False, f"Bad arguments for {tool_name}: {exc}")

    @property
    def _dispatch(self) -> dict[str, Callable[..., ToolResult]]:
        return {
            "read_file": lambda path: fs.read_file(self.root, path),
            "write_file": lambda path, content: fs.write_file(self.root, path, content),
            "edit_file": lambda path, old_string, new_string: fs.edit_file(
                self.root, path, old_string, new_string
            ),
            "list_dir": lambda path=".": fs.list_dir(self.root, path),
            "grep": lambda pattern, path=".": search.grep(self.root, pattern, path),
            "bash": lambda command: shell.bash(self.root, command),
        }
