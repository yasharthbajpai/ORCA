"""The escalation approval prompt.

Shown before anything crosses the device boundary, when the escalation
policy is `ask`. Displays exactly the masked payload that would be sent —
never the unmasked original — so the user is approving what actually
leaves the machine, not a summary of it.
"""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt

from orca.orchestrator import ApprovalDecision, EscalationRequest


def prompt_for_approval(console: Console, request: EscalationRequest) -> ApprovalDecision:
    body = (
        f"[orca.body]Question for advisor:[/orca.body] {request.question}\n\n"
        f"[orca.body]This is what would leave your Mac[/orca.body] "
        f"([orca.shield]{request.spans_masked} span(s) masked[/orca.shield]):\n\n"
        f"[orca.muted]{request.masked_preview}[/orca.muted]"
    )
    console.print(
        Panel(body, title="🔒 Escalation to cloud advisor", border_style="orca.border", title_align="left")
    )

    choice = Prompt.ask(
        "[orca.prompt]approve[/orca.prompt] / [orca.muted]keep-local[/orca.muted] / [orca.muted]edit[/orca.muted]",
        choices=["approve", "keep-local", "edit"],
        default="keep-local",
        console=console,
    )

    if choice == "approve":
        return ApprovalDecision(approved=True)
    if choice == "keep-local":
        return ApprovalDecision(approved=False)

    # edit: let the user rewrite the exact masked text before it's sent.
    console.print("[orca.muted]Edit the masked payload below (surrogates like <PERSON_1> stay valid):[/orca.muted]")
    edited = Prompt.ask("", default=request.masked_preview, console=console)
    return ApprovalDecision(approved=True, edited_masked_text=edited)


def make_auto_approval_callback(console: Console, *, auto: bool):
    """Build an approval callback for non-`ask` policies: auto-approves
    (policy=auto) or declines (policy=never) without prompting, but still
    tells the user in the transcript that it happened."""

    def _callback(request: EscalationRequest) -> ApprovalDecision:
        if auto:
            console.print(
                f"[orca.muted]  (auto-approved escalation — {request.spans_masked} span(s) masked)[/orca.muted]"
            )
            return ApprovalDecision(approved=True)
        return ApprovalDecision(approved=False)

    return _callback
