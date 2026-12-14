"""Stage 1 of the privacy shield: deterministic, regex-based detection.

This stage always runs, is fast, and has no false-negative-by-vibes risk on
structured secrets — a credit-card number either passes Luhn or it doesn't.
Stage 2 (`orca.privacy.classifier`) handles the fuzzier cases (names,
addresses, narrative PII) that regex fundamentally cannot catch.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from enum import Enum


class SpanCategory(str, Enum):
    EMAIL = "email"
    PHONE = "phone"
    CREDIT_CARD = "credit_card"
    SSN = "ssn"
    AADHAAR = "aadhaar"
    IBAN = "iban"
    IP_ADDRESS = "ip_address"
    API_KEY = "api_key"
    PRIVATE_KEY = "private_key"
    HOME_PATH = "home_path"
    HIGH_ENTROPY = "high_entropy"
    ENV_SECRET = "env_secret"
    PERSON = "person"
    ADDRESS = "address"
    ORGANIZATION = "organization"
    OTHER = "other"


@dataclass(frozen=True)
class Span:
    """A detected sensitive span of text."""

    start: int
    end: int
    text: str
    category: SpanCategory
    detector: str
    confidence: float = 1.0

    def overlaps(self, other: "Span") -> bool:
        return self.start < other.end and other.start < self.end


# --- Structured-secret regexes ------------------------------------------

_EMAIL_RE = re.compile(r"[A-Za-z0-9.\-_+%]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")

_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?\d{1,3}[\s.\-]?)?(?:\(\d{2,4}\)[\s.\-]?)?\d{3,4}[\s.\-]?\d{3,4}(?:[\s.\-]?\d{2,4})?(?!\d)"
)

_CREDIT_CARD_RE = re.compile(r"(?<!\d)\d(?:[ \-]?\d){12,18}(?!\d)")

_SSN_RE = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")

_AADHAAR_RE = re.compile(r"(?<!\d)\d{4}\s?\d{4}\s?\d{4}(?!\d)")

_IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b")

_IPV4_RE = re.compile(r"(?<!\d)(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?!\d)")

_IPV6_RE = re.compile(r"\b(?:[A-Fa-f0-9]{1,4}:){2,7}[A-Fa-f0-9]{1,4}\b")

# Shaped API keys / tokens for common providers.
_API_KEY_PATTERNS = [
    ("aws_access_key", re.compile(r"\b(AKIA|ASIA)[A-Z0-9]{16}\b")),
    ("aws_secret_hint", re.compile(r"\baws_secret_access_key\s*[=:]\s*['\"]?[A-Za-z0-9/+=]{40}['\"]?")),
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9\-_]{20,}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}\b")),
    ("bedrock_bearer", re.compile(r"\bAWS_BEARER_TOKEN_BEDROCK\s*[=:]\s*['\"]?[A-Za-z0-9\-_.]{20,}['\"]?")),
    ("generic_bearer", re.compile(r"\bBearer\s+[A-Za-z0-9\-_.]{20,}\b")),
]

_PEM_RE = re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----[\s\S]+?-----END (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")

_HOME_PATH_RE = re.compile(r"/(?:Users|home)/[A-Za-z0-9_.\-]+(?:/[A-Za-z0-9_.\-]+)*")

# Candidate tokens for entropy scanning: long alnum/symbol runs that look
# like opaque secrets rather than words or sentences.
_ENTROPY_CANDIDATE_RE = re.compile(r"\b[A-Za-z0-9+/_\-]{24,}\b")


def _luhn_valid(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    freq: dict[str, int] = {}
    for ch in s:
        freq[ch] = freq.get(ch, 0) + 1
    length = len(s)
    return -sum((count / length) * math.log2(count / length) for count in freq.values())


def _find(pattern: re.Pattern, text: str, category: SpanCategory, detector: str) -> list[Span]:
    return [
        Span(m.start(), m.end(), m.group(0), category, detector)
        for m in pattern.finditer(text)
    ]


def detect_credit_cards(text: str) -> list[Span]:
    spans = []
    for m in _CREDIT_CARD_RE.finditer(text):
        digits = re.sub(r"[ \-]", "", m.group(0))
        if 13 <= len(digits) <= 19 and _luhn_valid(digits):
            spans.append(Span(m.start(), m.end(), m.group(0), SpanCategory.CREDIT_CARD, "luhn"))
    return spans


def detect_api_keys(text: str) -> list[Span]:
    spans = []
    for name, pattern in _API_KEY_PATTERNS:
        spans.extend(_find(pattern, text, SpanCategory.API_KEY, name))
    return spans


def detect_high_entropy_tokens(text: str, *, threshold: float = 4.0) -> list[Span]:
    """Flag long opaque-looking tokens with high Shannon entropy.

    This is a coarse, order-of-magnitude filter for secrets that don't match
    a known shape (raw tokens, hashes, ad-hoc credentials pasted into logs).
    """
    spans = []
    for m in _ENTROPY_CANDIDATE_RE.finditer(text):
        token = m.group(0)
        # Skip tokens that are mostly one repeated character class run
        # (e.g. long dashes, underscores-as-separators) — low information.
        if len(set(token)) < 6:
            continue
        entropy = _shannon_entropy(token)
        if entropy >= threshold:
            spans.append(
                Span(
                    m.start(),
                    m.end(),
                    token,
                    SpanCategory.HIGH_ENTROPY,
                    "entropy",
                    confidence=min(1.0, entropy / 5.0),
                )
            )
    return spans


def detect_all(text: str) -> list[Span]:
    """Run every Stage 1 detector and return non-overlapping spans.

    Higher-precision detectors (structured formats, key shapes) win overlap
    ties over the coarse entropy scanner.
    """
    spans: list[Span] = []
    spans.extend(_find(_EMAIL_RE, text, SpanCategory.EMAIL, "regex"))
    spans.extend(_find(_PHONE_RE, text, SpanCategory.PHONE, "regex"))
    spans.extend(detect_credit_cards(text))
    spans.extend(_find(_SSN_RE, text, SpanCategory.SSN, "regex"))
    spans.extend(_find(_AADHAAR_RE, text, SpanCategory.AADHAAR, "regex"))
    spans.extend(_find(_IBAN_RE, text, SpanCategory.IBAN, "regex"))
    spans.extend(_find(_IPV4_RE, text, SpanCategory.IP_ADDRESS, "regex"))
    spans.extend(_find(_IPV6_RE, text, SpanCategory.IP_ADDRESS, "regex"))
    spans.extend(detect_api_keys(text))
    spans.extend(_find(_PEM_RE, text, SpanCategory.PRIVATE_KEY, "regex"))
    spans.extend(_find(_HOME_PATH_RE, text, SpanCategory.HOME_PATH, "regex"))
    spans.extend(detect_high_entropy_tokens(text))

    return _resolve_overlaps(spans)


# Precision ranking used to break ties when spans overlap: lower index wins.
_PRECISION_ORDER = [
    SpanCategory.PRIVATE_KEY,
    SpanCategory.API_KEY,
    SpanCategory.IBAN,
    SpanCategory.SSN,
    SpanCategory.CREDIT_CARD,
    SpanCategory.AADHAAR,
    SpanCategory.EMAIL,
    SpanCategory.IP_ADDRESS,
    SpanCategory.HOME_PATH,
    SpanCategory.PHONE,
    SpanCategory.HIGH_ENTROPY,
    SpanCategory.PERSON,
    SpanCategory.ADDRESS,
    SpanCategory.ORGANIZATION,
    SpanCategory.OTHER,
]


def _resolve_overlaps(spans: list[Span]) -> list[Span]:
    def rank(span: Span) -> int:
        try:
            return _PRECISION_ORDER.index(span.category)
        except ValueError:
            return len(_PRECISION_ORDER)

    ordered = sorted(spans, key=lambda s: (rank(s), s.start, -(s.end - s.start)))
    kept: list[Span] = []
    for span in ordered:
        if not any(span.overlaps(k) for k in kept):
            kept.append(span)
    return sorted(kept, key=lambda s: s.start)
