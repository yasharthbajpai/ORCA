"""The single contract every cloud advisor backend implements.

The orchestrator, privacy shield, and audit log only ever talk to this
interface — they never branch on which provider is behind it. That's what
lets Bedrock sit next to OpenAI/Anthropic/OpenRouter as a peer rather than
a special case.

Critically: an Advisor returns **text guidance only**. It gets no tool
access, no file handles, no shell. That asymmetry (driver has tools,
advisor does not) is what makes the privacy shield meaningful — the
advisor cannot reach back into the device even if it wanted to.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Protocol, runtime_checkable


@dataclass(frozen=True)
class Msg:
    role: str  # "user" | "assistant"
    content: str


class AdvisorError(Exception):
    """A user-facing, plain-English advisor error.

    Provider-specific exceptions (botocore ClientError, httpx.HTTPStatusError,
    etc.) get caught and translated into this at the backend boundary, so
    the orchestrator and UI never need to know about provider SDKs.
    """

    def __init__(self, message: str, *, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


@runtime_checkable
class Advisor(Protocol):
    """The contract. `name` and `model_id` are for display/audit only."""

    name: str
    model_id: str

    def stream(self, system: str, messages: list[Msg], max_tokens: int) -> Iterator[str]:
        """Yield text chunks. Raises AdvisorError on failure."""
        ...

    def probe(self) -> tuple[bool, str]:
        """Cheap readiness check: (ready, detail). Used by the splash
        screen's 'Cloud Advisor' status segment. Must not make a network
        call that costs tokens — credential presence only."""
        ...
