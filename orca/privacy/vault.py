"""The in-memory surrogate vault.

Detected spans (from both the regex stage and the local classifier stage)
get replaced with stable surrogates like `<PERSON_1>` or `<ACCOUNT_2>`.
The reverse map lives only in process memory — it is never written to disk
and never sent anywhere — so an advisor's reply can be restored to the
real values before the local model or the user ever sees it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from orca.privacy.detectors import Span, SpanCategory

_SURROGATE_LABELS = {
    SpanCategory.EMAIL: "EMAIL",
    SpanCategory.PHONE: "PHONE",
    SpanCategory.CREDIT_CARD: "CARD",
    SpanCategory.SSN: "SSN",
    SpanCategory.AADHAAR: "AADHAAR",
    SpanCategory.IBAN: "IBAN",
    SpanCategory.IP_ADDRESS: "IP",
    SpanCategory.API_KEY: "API_KEY",
    SpanCategory.PRIVATE_KEY: "PRIVATE_KEY",
    SpanCategory.HOME_PATH: "PATH",
    SpanCategory.HIGH_ENTROPY: "SECRET",
    SpanCategory.ENV_SECRET: "ENV",
    SpanCategory.PERSON: "PERSON",
    SpanCategory.ADDRESS: "ADDRESS",
    SpanCategory.ORGANIZATION: "ORG",
    SpanCategory.OTHER: "REDACTED",
}


@dataclass
class MaskResult:
    """The outcome of masking one piece of text before it leaves the device."""

    masked_text: str
    original_text: str
    spans: list[Span] = field(default_factory=list)
    surrogate_map: dict[str, str] = field(default_factory=dict)  # surrogate -> original

    @property
    def count(self) -> int:
        return len(self.spans)

    @property
    def category_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for span in self.spans:
            counts[span.category.value] = counts.get(span.category.value, 0) + 1
        return counts


class Vault:
    """Holds surrogate <-> real-value mappings for the lifetime of a session.

    A single Vault instance should be reused across the whole escalation
    (mask -> send -> receive -> restore) so restoring a reply can look up
    the same surrogates that were minted for the request.
    """

    def __init__(self) -> None:
        self._counters: dict[str, int] = {}
        self._value_to_surrogate: dict[str, str] = {}
        self._surrogate_to_value: dict[str, str] = {}

    def reset(self) -> None:
        self._counters.clear()
        self._value_to_surrogate.clear()
        self._surrogate_to_value.clear()

    def _surrogate_for(self, span: Span) -> str:
        # Stable per-value: the same real value always gets the same
        # surrogate within a session, so an advisor discussing "the same
        # person twice" sees a consistent, correlatable placeholder.
        existing = self._value_to_surrogate.get(span.text)
        if existing:
            return existing

        label = _SURROGATE_LABELS.get(span.category, "REDACTED")
        self._counters[label] = self._counters.get(label, 0) + 1
        surrogate = f"<{label}_{self._counters[label]}>"
        self._value_to_surrogate[span.text] = surrogate
        self._surrogate_to_value[surrogate] = span.text
        return surrogate

    def mask(self, text: str, spans: list[Span]) -> MaskResult:
        """Replace each span with a stable surrogate, right-to-left so
        earlier offsets stay valid."""
        ordered = sorted(spans, key=lambda s: s.start, reverse=True)
        masked = text
        local_map: dict[str, str] = {}
        for span in ordered:
            surrogate = self._surrogate_for(span)
            masked = masked[: span.start] + surrogate + masked[span.end :]
            local_map[surrogate] = span.text

        return MaskResult(
            masked_text=masked,
            original_text=text,
            spans=sorted(spans, key=lambda s: s.start),
            surrogate_map=local_map,
        )

    def restore(self, text: str) -> str:
        """Replace every known surrogate in `text` with its real value.

        Used on an advisor's reply before it reaches the local model or the
        user, so masking is invisible on the way back.
        """
        restored = text
        # Longest surrogate keys first to avoid partial-token collisions.
        for surrogate in sorted(self._surrogate_to_value, key=len, reverse=True):
            if surrogate in restored:
                restored = restored.replace(surrogate, self._surrogate_to_value[surrogate])
        return restored

    def __len__(self) -> int:
        return len(self._surrogate_to_value)
