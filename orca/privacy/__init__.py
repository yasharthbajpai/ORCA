"""The Orca privacy shield: two detection stages plus the surrogate vault.

`PrivacyShield` is the facade the orchestrator and tools actually call. It
always runs Stage 1 (regex/validators, `orca.privacy.detectors`) and
optionally augments with Stage 2 (the local classifier model,
`orca.privacy.classifier`) when it's loaded — degrading gracefully, and
reporting that degradation, rather than silently dropping coverage.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from orca.privacy.classifier import PrivacyClassifier
from orca.privacy.detectors import Span, detect_all
from orca.privacy.vault import MaskResult, Vault


MAX_NARRATIVE_CHARS = 4000


class ShieldState(str, Enum):
    ACTIVE = "active"          # both stages available
    DEGRADED = "degraded"      # regex only, classifier unavailable
    OFFLINE = "offline"        # not yet initialized


@dataclass
class ShieldStatus:
    state: ShieldState
    classifier_loaded: bool


class PrivacyShield:
    """Runs both detection stages and mediates all text crossing the
    device boundary through a single Vault."""

    def __init__(self, *, use_classifier: bool = True) -> None:
        self.vault = Vault()
        self._classifier = PrivacyClassifier() if use_classifier else None
        self._initialized = False

    def warm_up(self) -> None:
        """Load the Stage 2 classifier eagerly (e.g. at startup) rather
        than lazily on first use, so the splash screen's readiness probe
        reflects reality immediately."""
        if self._classifier is not None:
            try:
                self._classifier.load()
            except Exception:
                pass
        self._initialized = True

    def status(self) -> ShieldStatus:
        classifier_loaded = bool(self._classifier and self._classifier.is_loaded)
        if not self._initialized:
            state = ShieldState.OFFLINE
        elif self._classifier is None or classifier_loaded:
            state = ShieldState.ACTIVE
        else:
            state = ShieldState.DEGRADED
        return ShieldStatus(state=state, classifier_loaded=classifier_loaded)

    def detect(self, text: str, *, narrative: bool = True) -> list[Span]:
        """Stage 1 always; Stage 2 (the local model) only for free-form prose
        the user wrote. Running a small LLM over code and tool output is slow
        and noisy, and secrets there are what Stage 1 is for."""
        spans = detect_all(text)
        if narrative and self._classifier is not None and len(text) <= MAX_NARRATIVE_CHARS:
            classifier_spans = self._classifier.classify(text)
            spans = _merge_non_overlapping(spans, classifier_spans)
        return spans

    def mask(self, text: str, *, narrative: bool = True) -> MaskResult:
        """Detect + substitute in one call."""
        spans = self.detect(text, narrative=narrative)
        return self.vault.mask(text, spans)

    def restore(self, text: str) -> str:
        return self.vault.restore(text)


def _merge_non_overlapping(primary: list[Span], secondary: list[Span]) -> list[Span]:
    merged = list(primary)
    for span in secondary:
        if not any(span.overlaps(existing) for existing in merged):
            merged.append(span)
    return sorted(merged, key=lambda s: s.start)


__all__ = [
    "PrivacyShield",
    "ShieldState",
    "ShieldStatus",
    "Span",
    "MaskResult",
    "Vault",
]
