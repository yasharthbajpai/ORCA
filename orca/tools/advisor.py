"""The ask_advisor tool: the ONLY path by which context can leave the device.

Split into two phases so the orchestrator can show the user exactly what
would leave the machine *before* it does:

1. `prepare_escalation` — masks the context through the privacy shield and
   returns the payload that *would* be sent, with nothing yet transmitted.
2. `send_to_advisor` — actually calls the advisor with the (approved,
   possibly user-edited) masked payload, and restores any surrogates in
   the reply before it reaches the local model or the user.

The advisor gets masked text and returns text guidance only — never a tool
call, never file access.
"""

from __future__ import annotations

from dataclasses import dataclass

from orca.models.cloud.base import Advisor, AdvisorError, Msg
from orca.privacy import PrivacyShield
from orca.privacy.vault import MaskResult
from orca.tools.fs import ToolResult

_ADVISOR_SYSTEM_PROMPT = (
    "You are an advisor consulted by a local AI agent running on a user's "
    "device. You have no tools and no file access. Some identifying "
    "details in the context have been replaced with placeholders like "
    "<PERSON_1> for privacy — treat them as opaque references and answer "
    "around them. Give concise, actionable guidance."
)


@dataclass
class AdvisorCallResult:
    tool_result: ToolResult
    spans_masked: int


def prepare_escalation(shield: PrivacyShield, context: str) -> MaskResult:
    """Mask `context` and return the payload that would be sent — without
    sending anything. This is what the approval UI shows the user."""
    return shield.mask(context)


def send_to_advisor(
    shield: PrivacyShield,
    advisor: Advisor,
    question: str,
    mask_result: MaskResult,
    *,
    max_tokens: int = 1024,
) -> AdvisorCallResult:
    """Send an already-masked payload (from `prepare_escalation`, and
    already approved by the user) to the advisor, and restore surrogates
    in the reply."""
    user_content = f"Context:\n{mask_result.masked_text}\n\nQuestion: {question}"

    try:
        chunks = list(
            advisor.stream(_ADVISOR_SYSTEM_PROMPT, [Msg(role="user", content=user_content)], max_tokens)
        )
    except AdvisorError as exc:
        return AdvisorCallResult(tool_result=ToolResult(False, str(exc)), spans_masked=mask_result.count)

    reply = "".join(chunks)
    restored = shield.restore(reply)
    return AdvisorCallResult(tool_result=ToolResult(True, restored), spans_masked=mask_result.count)


def ask_advisor(
    shield: PrivacyShield,
    advisor: Advisor,
    question: str,
    context: str,
    *,
    max_tokens: int = 1024,
    approve: bool = True,
) -> AdvisorCallResult:
    """Convenience one-shot wrapper for callers that don't need the
    two-phase preview (e.g. `auto` escalation policy, or tests)."""
    mask_result = prepare_escalation(shield, context)
    if not approve:
        return AdvisorCallResult(tool_result=ToolResult(False, "Escalation declined by user."), spans_masked=mask_result.count)
    return send_to_advisor(shield, advisor, question, mask_result, max_tokens=max_tokens)
