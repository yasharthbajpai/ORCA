"""The agent loop: one task, as many model turns as it needs.

    send → stream the model's turn → for each tool call: permission → run
    locally → mask the output → send results back → … → final answer

The same loop drives every provider. It owns the three things a provider
must not: what's *allowed* (permissions), what *leaves the machine* (the
privacy gateway), and what's *recorded* (the audit log).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from orca.agent.providers.base import Provider, ProviderError, ToolCall, ToolResultMsg
from orca.agent.tools import ToolExecutor, ToolOutcome, is_mutating
from orca.audit import record_escalation
from orca.privacy.gateway import PrivacyGateway

MAX_STEPS = 50


@dataclass
class Decision:
    allow: bool
    remember: bool = False  # "yes, for this session"
    feedback: str = ""      # what to do instead, when declined


class AgentHooks:
    """What the UI listens to. Every method is optional."""

    def on_turn_start(self, step: int) -> None: ...
    def on_text(self, chunk: str) -> None: ...
    def on_status(self, message: str) -> None: ...
    def on_turn_end(self, text: str, has_tools: bool) -> None: ...
    def on_notice(self, message: str) -> None: ...
    def on_tool_start(self, call: ToolCall, label: str) -> None: ...
    def on_tool_done(self, call: ToolCall, label: str, outcome: ToolOutcome, masked: int) -> None: ...
    def on_tool_denied(self, call: ToolCall, label: str) -> None: ...
    def on_error(self, message: str) -> None: ...
    def on_interrupt(self) -> None: ...

    def ask_permission(self, name: str, label: str, preview: str, warning: str) -> Decision:
        return Decision(allow=False)


@dataclass
class TaskResult:
    text: str = ""
    steps: int = 0
    masked: int = 0
    withheld: int = 0
    error: str = ""
    interrupted: bool = False


class _RestoreStream:
    """Swaps privacy placeholders back to real values in streamed text, even
    when a placeholder like <API_KEY_1> is split across two chunks."""

    def __init__(self, restore: Callable[[str], str], sink: Callable[[str], None]) -> None:
        self.restore = restore
        self.sink = sink
        self.buf = ""

    def feed(self, chunk: str) -> None:
        self.buf += chunk
        cut = self.buf.rfind("<")
        if cut != -1 and ">" not in self.buf[cut:] and len(self.buf) - cut <= 40:
            emit, self.buf = self.buf[:cut], self.buf[cut:]
        else:
            emit, self.buf = self.buf, ""
        if emit:
            self.sink(self.restore(emit))

    def flush(self) -> None:
        if self.buf:
            self.sink(self.restore(self.buf))
            self.buf = ""


class AgentSession:
    def __init__(
        self,
        provider: Provider,
        executor: ToolExecutor,
        gateway: PrivacyGateway,
        hooks: AgentHooks,
        *,
        yolo: bool = False,
        region: str | None = None,
    ) -> None:
        self.provider = provider
        self.executor = executor
        self.gateway = gateway
        self.hooks = hooks
        self.yolo = yolo
        self.region = region
        self.allowed: set[str] = set()   # tools approved "for this session"
        self.total_masked = 0
        self._counts: dict[str, int] = {}
        self._sent: list[str] = []

    # --- privacy plumbing --------------------------------------------------

    def _mask(self, text: str, *, narrative: bool = False) -> tuple[str, int]:
        if not self.provider.is_remote:
            return text, 0
        result = self.gateway.outbound(text, narrative=narrative)
        for cat, n in result.category_counts.items():
            self._counts[cat] = self._counts.get(cat, 0) + n
        self.total_masked += result.count
        return result.masked_text, result.count

    def _audit(self, success: bool, detail: str = "") -> None:
        if self.provider.is_remote and self._sent:
            record_escalation(
                provider=self.provider.name,
                model_id=self.provider.model,
                masked_payload="\n".join(self._sent),
                surrogate_counts=dict(self._counts),
                success=success,
                region=self.region,
                detail=detail,
            )
        self._sent, self._counts = [], {}

    def reset(self) -> None:
        self.provider.reset()
        self.gateway.shield.vault.reset()
        self.allowed.clear()
        self.total_masked = 0

    # --- the task ----------------------------------------------------------

    def ask(self, text: str) -> TaskResult:
        result = TaskResult()
        self.gateway.stats.reset()
        mark = self.provider.checkpoint()
        masked_user, n = self._mask(text, narrative=True)
        result.masked += n
        self._sent.append(masked_user)
        self.provider.add_user(masked_user)

        pending: list[ToolCall] = []
        results: list[ToolResultMsg] = []
        try:
            for step in range(1, MAX_STEPS + 1):
                result.steps = step
                self.hooks.on_turn_start(step)
                stream = _RestoreStream(self.gateway.inbound, self.hooks.on_text)
                try:
                    turn = self.provider.run_turn(stream.feed, self.hooks.on_status)
                except ProviderError as exc:
                    self.provider.rollback(mark)
                    self._audit(False, str(exc))
                    result.error = str(exc)
                    self.hooks.on_error(str(exc))
                    break
                stream.flush()
                self._audit(True)
                self.hooks.on_turn_end(self.gateway.inbound(turn.text), bool(turn.tool_calls) and turn.stop_reason != "refusal")
                if turn.notice:
                    self.hooks.on_notice(turn.notice)

                if turn.stop_reason == "pause_turn":
                    continue
                if not turn.tool_calls or turn.stop_reason == "refusal":
                    result.text = self.gateway.inbound(turn.text).strip()
                    break

                pending = list(turn.tool_calls)
                results = []
                if turn.stop_reason == "max_tokens":
                    # The model ran out of room mid-call; its input can't be trusted.
                    for call in pending:
                        results.append(ToolResultMsg(call.id, call.name, "Your reply was cut off by the output limit; "
                                                     "the call was not run. Try again with a smaller step.", True))
                    self.provider.add_tool_results(results)
                    pending, results = [], []
                    continue

                for call in list(pending):
                    results.append(self._run_call(call, result))
                    pending.remove(call)
                masked_results = results
                self._sent.extend(r.text for r in masked_results)
                self.provider.add_tool_results(results)
                pending, results = [], []
            else:
                result.error = f"Stopped after {MAX_STEPS} steps without a final answer."
                self.hooks.on_error(result.error)
        except KeyboardInterrupt:
            result.interrupted = True
            if pending:
                # Close every open tool call so the history stays valid.
                done = {r.call_id for r in results}
                for call in pending:
                    if call.id not in done:
                        results.append(ToolResultMsg(call.id, call.name, "Interrupted by the user.", True))
                self.provider.add_tool_results(results)
            else:
                self.provider.rollback(mark)
            self._sent, self._counts = [], {}
            self.hooks.on_interrupt()

        result.withheld = self.gateway.stats.withheld_files
        return result

    def _run_call(self, call: ToolCall, result: TaskResult) -> ToolResultMsg:
        real_input = self.gateway.inbound(call.input)
        label = self.executor.describe(call.name, real_input if isinstance(real_input, dict) else {})
        self.hooks.on_tool_start(call, label)

        if is_mutating(call.name) and not self.yolo and call.name not in self.allowed:
            warning = ""
            if call.name == "Bash" and self.executor.touches_local_only(str(real_input.get("command", ""))):
                warning = "This command touches a file that holds secrets. Its output will stay on your machine."
            decision = self.hooks.ask_permission(call.name, label, self.executor.preview(call.name, real_input), warning)
            if not decision.allow:
                self.hooks.on_tool_denied(call, label)
                note = f" The user said: {decision.feedback}" if decision.feedback else ""
                return ToolResultMsg(call.id, call.name, f"The user declined this {call.name} call.{note}", True)
            if decision.remember:
                self.allowed.add(call.name)

        outcome = self.executor.execute(call.name, real_input)
        shown = (
            "[output withheld: the command touched a file that stays on the user's machine]"
            if outcome.hide_output_from_model
            else outcome.output
        )
        text, n = self._mask(shown)
        result.masked += n
        self.hooks.on_tool_done(call, label, outcome, n)
        return ToolResultMsg(call.id, call.name, text, not outcome.ok)
