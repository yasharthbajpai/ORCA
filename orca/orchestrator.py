"""The deterministic orchestrator: owns the agent loop and tool authority.

This is plain Python, not an LLM. The local model *proposes* actions via
tool calls; this loop decides whether to execute them, executes approved
ones in the sandbox, and feeds results back. The cloud advisor is reached
only through the `ask_advisor` tool, which is intercepted here (not
dispatched through the flat tool registry) because escalation needs a
privacy-shield preview and a user-approval step that a plain tool call
can't express.

Every real phase transition emits a `DiveEvent` that the UI's live dive
view (`orca.ui.dive`) renders — the six mockup phases (Inspecting files /
Thinking locally / Masking sensitive data / Asking cloud advisor /
Processing advice locally / Executing action) are not animation, they are
this loop's actual states.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable

from orca.audit import record_escalation
from orca.config import OrcaConfig, apply_bedrock_env
from orca.models.cloud.base import Advisor
from orca.models.local import LocalEngine, ToolCall
from orca.privacy import PrivacyShield
from orca.tools import advisor as advisor_tool
from orca.tools.registry import ToolRegistry

MAX_LOOP_ITERATIONS = 12


class Phase(str, Enum):
    INSPECTING = "inspecting_files"
    THINKING = "thinking_locally"
    MASKING = "masking_sensitive_data"
    ASKING_CLOUD = "asking_cloud_advisor"
    PROCESSING_ADVICE = "processing_advice_locally"
    EXECUTING = "executing_action"


class PhaseState(str, Enum):
    ACTIVE = "active"
    DONE = "done"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class DiveEvent:
    phase: Phase
    state: PhaseState
    iteration: int
    detail: str = ""


class EscalationPolicy(str, Enum):
    ASK = "ask"
    AUTO = "auto"
    NEVER = "never"


@dataclass
class EscalationRequest:
    """Handed to the approval callback so it can render the masked
    payload and ask for approve / keep-local / edit."""

    question: str
    masked_preview: str
    spans_masked: int


@dataclass
class ApprovalDecision:
    approved: bool
    edited_masked_text: str | None = None  # if the user edited the preview


ApprovalCallback = Callable[[EscalationRequest], ApprovalDecision]
DiveEventSink = Callable[[DiveEvent], None]


@dataclass
class DiveResult:
    final_text: str
    iterations: int
    escalated: bool
    spans_masked_total: int


class Orchestrator:
    def __init__(
        self,
        *,
        root: Path,
        config: OrcaConfig,
        local_engine: LocalEngine,
        shield: PrivacyShield,
        advisor: Advisor,
        on_event: DiveEventSink | None = None,
        on_approval: ApprovalCallback | None = None,
        yolo: bool = False,
    ) -> None:
        self.root = root
        self.config = config
        self.local_engine = local_engine
        self.shield = shield
        self.advisor = advisor
        self.tools = ToolRegistry(root=root)
        self.on_event = on_event or (lambda e: None)
        self.on_approval = on_approval or (lambda r: ApprovalDecision(approved=False))
        self.yolo = yolo

        apply_bedrock_env(config)

    def _emit(self, phase: Phase, state: PhaseState, iteration: int, detail: str = "") -> None:
        self.on_event(DiveEvent(phase=phase, state=state, iteration=iteration, detail=detail))

    def run(self, task: str, *, system_prompt: str = "") -> DiveResult:
        policy = EscalationPolicy(self.config.policy.escalation)
        messages: list[dict] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": task})

        escalated_any = False
        spans_masked_total = 0
        final_text = ""

        for iteration in range(1, MAX_LOOP_ITERATIONS + 1):
            self._emit(Phase.INSPECTING, PhaseState.ACTIVE, iteration)
            # "Inspecting files" covers whatever tool calls the previous
            # turn queued; on the very first turn there's nothing to
            # inspect yet, so this phase is marked done immediately and the
            # real file tool calls (read_file/list_dir/grep) show up as
            # their own EXECUTING phases below.
            self._emit(Phase.INSPECTING, PhaseState.DONE, iteration)

            self._emit(Phase.THINKING, PhaseState.ACTIVE, iteration)
            result = self.local_engine.generate(messages, tools=self.tools.schemas())
            self._emit(Phase.THINKING, PhaseState.DONE, iteration)

            if not result.tool_calls:
                final_text = result.text.strip()
                messages.append({"role": "assistant", "content": result.text})
                self._skip_remaining_phases(iteration)
                break

            messages.append({"role": "assistant", "content": result.text})

            for call in result.tool_calls:
                if call.name == "ask_advisor":
                    handled = self._handle_ask_advisor(call, policy, iteration)
                    escalated_any = escalated_any or handled.escalated
                    spans_masked_total += handled.spans_masked
                    messages.append({"role": "user", "content": f"Tool result ({call.name}): {handled.output}"})
                    continue

                if self.tools.is_mutating(call.name) and not self.yolo:
                    self._emit(
                        Phase.EXECUTING,
                        PhaseState.SKIPPED,
                        iteration,
                        detail=f"{call.name} needs confirmation (use --yolo to auto-approve)",
                    )
                    messages.append(
                        {
                            "role": "user",
                            "content": f"Tool result ({call.name}): skipped — requires user confirmation.",
                        }
                    )
                    continue

                self._emit(Phase.EXECUTING, PhaseState.ACTIVE, iteration, detail=call.name)
                tool_result = self.tools.call(call.name, call.arguments)
                self._emit(
                    Phase.EXECUTING,
                    PhaseState.DONE if tool_result.ok else PhaseState.FAILED,
                    iteration,
                    detail=call.name,
                )
                messages.append({"role": "user", "content": f"Tool result ({call.name}): {tool_result.output}"})
        else:
            final_text = "Reached the maximum number of steps for this task without a final answer."

        return DiveResult(
            final_text=final_text,
            iterations=iteration,
            escalated=escalated_any,
            spans_masked_total=spans_masked_total,
        )

    def _skip_remaining_phases(self, iteration: int) -> None:
        for phase in (Phase.MASKING, Phase.ASKING_CLOUD, Phase.PROCESSING_ADVICE, Phase.EXECUTING):
            self._emit(phase, PhaseState.SKIPPED, iteration, detail="stayed local")

    @dataclass
    class _EscalationOutcome:
        output: str
        escalated: bool
        spans_masked: int

    def _handle_ask_advisor(self, call: ToolCall, policy: EscalationPolicy, iteration: int) -> "Orchestrator._EscalationOutcome":
        question = call.arguments.get("question", "")
        context = call.arguments.get("context", "")

        if policy == EscalationPolicy.NEVER:
            self._emit(Phase.ASKING_CLOUD, PhaseState.SKIPPED, iteration, detail="policy: never")
            return self._EscalationOutcome(
                output="Escalation to the cloud advisor is disabled by policy. Answer using only local information.",
                escalated=False,
                spans_masked=0,
            )

        self._emit(Phase.MASKING, PhaseState.ACTIVE, iteration)
        mask_result = advisor_tool.prepare_escalation(self.shield, context)
        self._emit(Phase.MASKING, PhaseState.DONE, iteration, detail=f"{mask_result.count} spans masked")

        approved = True
        if policy == EscalationPolicy.ASK:
            decision = self.on_approval(
                EscalationRequest(
                    question=question,
                    masked_preview=mask_result.masked_text,
                    spans_masked=mask_result.count,
                )
            )
            approved = decision.approved
            if approved and decision.edited_masked_text is not None:
                mask_result.masked_text = decision.edited_masked_text

        if not approved:
            self._emit(Phase.ASKING_CLOUD, PhaseState.SKIPPED, iteration, detail="declined by user")
            return self._EscalationOutcome(
                output="User declined to escalate this to the cloud advisor. Answer using only local information.",
                escalated=False,
                spans_masked=mask_result.count,
            )

        self._emit(Phase.ASKING_CLOUD, PhaseState.ACTIVE, iteration, detail=self.advisor.name)
        outcome = advisor_tool.send_to_advisor(self.shield, self.advisor, question, mask_result)
        self._emit(
            Phase.ASKING_CLOUD,
            PhaseState.DONE if outcome.tool_result.ok else PhaseState.FAILED,
            iteration,
            detail=self.advisor.name,
        )

        region = getattr(self.advisor, "region", None)
        record_escalation(
            provider=self.advisor.name,
            model_id=getattr(self.advisor, "model_id", ""),
            masked_payload=mask_result.masked_text,
            surrogate_counts=mask_result.category_counts,
            success=outcome.tool_result.ok,
            region=region,
            detail="" if outcome.tool_result.ok else outcome.tool_result.output,
        )

        self._emit(Phase.PROCESSING_ADVICE, PhaseState.ACTIVE, iteration)
        # "Processing advice locally" is the next local-model turn that
        # consumes this tool result — it's marked done here since the
        # actual processing happens in the *next* loop iteration's
        # THINKING phase, but the user-facing label matches the mockup.
        self._emit(Phase.PROCESSING_ADVICE, PhaseState.DONE, iteration)

        return self._EscalationOutcome(
            output=outcome.tool_result.output,
            escalated=True,
            spans_masked=mask_result.count,
        )
