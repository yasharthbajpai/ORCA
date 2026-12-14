"""The 'Orca says:' answer panel.

Supports an optional structured schema for ranked hypotheses with
confidence bars, matching the product mockup — but the numbers are
labeled explicitly as **model-reported confidence**, not calibrated
probability. A small 4-bit local model's self-reported confidence is only
weakly correlated with correctness; presenting it as anything stronger
would be misleading. When the model returns plain prose instead of the
JSON schema, we just print the prose.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)

BAR_WIDTH = 20


@dataclass
class Hypothesis:
    claim: str
    confidence: float  # 0..1, model-reported


@dataclass
class StructuredAnswer:
    summary: str
    hypotheses: list[Hypothesis] = field(default_factory=list)
    next_steps: list[str] = field(default_factory=list)


def try_parse_structured(text: str) -> StructuredAnswer | None:
    match = _JSON_RE.search(text)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if "summary" not in data:
        return None

    hypotheses = [
        Hypothesis(claim=str(h.get("claim", "")), confidence=float(h.get("confidence", 0.0)))
        for h in data.get("hypotheses", [])
        if isinstance(h, dict) and h.get("claim")
    ]
    next_steps = [str(s) for s in data.get("next_steps", [])]
    return StructuredAnswer(summary=str(data["summary"]), hypotheses=hypotheses, next_steps=next_steps)


def _bar(confidence: float) -> str:
    filled = round(max(0.0, min(1.0, confidence)) * BAR_WIDTH)
    return "█" * filled + "░" * (BAR_WIDTH - filled)


def privacy_footer(*, spans_masked_total: int, escalated: bool) -> str:
    """Generated from real vault/escalation state, never a hardcoded string."""
    if not escalated:
        return "Stayed fully local. 🔒"
    if spans_masked_total == 0:
        return "No secrets were harmed. 🔒"
    plural = "secret" if spans_masked_total == 1 else "secrets"
    return f"{spans_masked_total} {plural} masked before leaving. 🔒"


def render_answer(console: Console, text: str, *, spans_masked_total: int, escalated: bool) -> None:
    text = re.sub(r"<think>.*?(?:</think>|\Z)", "", text, flags=re.DOTALL).strip()
    structured = try_parse_structured(text)
    body = Text()

    if structured:
        body.append(structured.summary + "\n", style="orca.body")
        if structured.hypotheses:
            body.append("\n")
            ranked = sorted(structured.hypotheses, key=lambda h: h.confidence, reverse=True)
            for i, h in enumerate(ranked, start=1):
                pct = round(h.confidence * 100)
                body.append(f"  {i}. {h.claim:<24}", style="orca.body")
                body.append(f" {_bar(h.confidence)} ", style="orca.primary")
                body.append(f"{pct}%\n", style="orca.muted")
            body.append("  (model-reported confidence, not a calibrated probability)\n", style="orca.muted")
        if structured.next_steps:
            body.append("\n  Next steps:\n", style="orca.heading")
            for step in structured.next_steps:
                body.append(f"    • {step}\n", style="orca.body")
    else:
        body.append(text.strip() + "\n", style="orca.body")

    body.append("\n" + privacy_footer(spans_masked_total=spans_masked_total, escalated=escalated), style="orca.shield")

    console.print(
        Panel(body, title="🐋 Orca says:", title_align="left", border_style="orca.border")
    )
