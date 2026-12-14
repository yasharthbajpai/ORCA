"""Stage 2 of the privacy shield: an on-device model for the PII regex
cannot catch — person names, street addresses, employer names, and
medical/financial narrative.

This always runs against the small `shield` model (`mlx-community/Qwen3-0.6B-4bit`),
which stays co-resident with whichever driver model is loaded — at 0.35GB
it's cheap enough to never unload, unlike the driver.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from orca.models.registry import DEFAULT_CLASSIFIER, MODEL_REGISTRY
from orca.privacy.detectors import Span, SpanCategory

_CATEGORY_MAP = {
    "person": SpanCategory.PERSON,
    "address": SpanCategory.ADDRESS,
    "organization": SpanCategory.ORGANIZATION,
    "employer": SpanCategory.ORGANIZATION,
    "medical": SpanCategory.OTHER,
    "financial": SpanCategory.OTHER,
}

_SYSTEM_PROMPT = (
    "You are a privacy-detection classifier running locally on a user's "
    "device. Given a block of text, identify spans containing: person "
    "names, street/home addresses, employer or organization names, and "
    "narrative medical or financial details that could identify someone. "
    "Do NOT flag emails, phone numbers, card numbers, or API keys — those "
    "are handled separately. Respond with ONLY a JSON array, no prose, in "
    'the form: [{"text": "<exact substring>", "category": "person|address|'
    'organization|medical|financial"}]. If nothing qualifies, respond with []'
)

_JSON_ARRAY_RE = re.compile(r"\[.*\]", re.DOTALL)


@dataclass
class ClassifierStatus:
    loaded: bool
    repo_id: str


class PrivacyClassifier:
    """Wraps a small local model to flag narrative PII the regex stage misses."""

    def __init__(self, repo_id: str | None = None) -> None:
        spec = MODEL_REGISTRY[DEFAULT_CLASSIFIER]
        self.repo_id = repo_id or spec.repo_id
        self._engine = None

    @property
    def is_loaded(self) -> bool:
        return self._engine is not None and self._engine.is_loaded

    def load(self) -> None:
        from orca.models.local import LocalEngine

        self._engine = LocalEngine(self.repo_id)
        self._engine.load()

    def unload(self) -> None:
        if self._engine:
            self._engine.unload()
            self._engine = None

    def status(self) -> ClassifierStatus:
        return ClassifierStatus(loaded=self.is_loaded, repo_id=self.repo_id)

    def classify(self, text: str, *, max_tokens: int = 512) -> list[Span]:
        """Return narrative-PII spans found by the local classifier model.

        On any failure to load, generate, or parse a response, this
        degrades to returning no additional spans rather than raising —
        Stage 1 regex coverage still applies, and the caller (the vault /
        UI) is responsible for surfacing that the shield is "Degraded"
        rather than "Active" when this stage is unavailable.
        """
        if not text.strip():
            return []

        try:
            if not self.is_loaded:
                self.load()

            messages = [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": text},
            ]
            result = self._engine.generate(messages, max_tokens=max_tokens, enable_thinking=False)
            return self._parse_response(text, result.text)
        except Exception:
            return []

    def _parse_response(self, original_text: str, response_text: str) -> list[Span]:
        match = _JSON_ARRAY_RE.search(response_text)
        if not match:
            return []
        try:
            items = json.loads(match.group(0))
        except json.JSONDecodeError:
            return []

        spans: list[Span] = []
        search_from = 0
        for item in items:
            if not isinstance(item, dict):
                continue
            snippet = str(item.get("text", "")).strip()
            category_raw = str(item.get("category", "")).lower()
            if not snippet:
                continue
            category = _CATEGORY_MAP.get(category_raw, SpanCategory.OTHER)

            idx = original_text.find(snippet, search_from)
            if idx == -1:
                idx = original_text.find(snippet)
            if idx == -1:
                # Model hallucinated a span not present verbatim; skip it
                # rather than guess at an offset.
                continue

            spans.append(
                Span(
                    start=idx,
                    end=idx + len(snippet),
                    text=snippet,
                    category=category,
                    detector="local_classifier",
                    confidence=0.8,
                )
            )
        return spans
