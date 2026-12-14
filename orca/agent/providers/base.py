"""The contract every provider adapter implements.

An adapter owns its conversation in the provider's *native* message format,
so provider-specific blocks (Claude thinking, Gemini thought signatures)
round-trip untouched. The agent loop only ever sees `Turn`s and tool calls.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

TextSink = Callable[[str], None]
StatusSink = Callable[[str], None]


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict[str, Any]


@dataclass
class ToolResultMsg:
    call_id: str
    name: str
    text: str
    is_error: bool = False


@dataclass
class Turn:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    # end_turn | tool_use | max_tokens | refusal | pause_turn
    stop_reason: str = "end_turn"
    notice: str = ""  # e.g. "claude-x declined; claude-y continued"


class ProviderError(Exception):
    """A plain-English failure from a provider, safe to show the user."""

    def __init__(self, message: str, *, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


class Provider(Protocol):
    name: str
    model: str
    is_remote: bool

    def add_user(self, text: str) -> None: ...

    def run_turn(self, on_text: TextSink, on_status: StatusSink) -> Turn:
        """Stream one model turn. Raises ProviderError on failure."""
        ...

    def add_tool_results(self, results: list[ToolResultMsg]) -> None: ...

    def checkpoint(self) -> int:
        """A marker for the history as it is now."""
        ...

    def rollback(self, mark: int) -> None:
        """Drop everything after `checkpoint()`'s marker (used on Ctrl-C)."""
        ...

    def reset(self) -> None: ...

    def probe(self) -> tuple[bool, str]:
        """Cheap readiness check (credential presence only, no network)."""
        ...


def tool_schema_openai(spec: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {"name": spec["name"], "description": spec["description"], "parameters": spec["input_schema"]},
    }
