"""Orchestrator tests using fake local engine / advisor stand-ins, so they
run without downloading any MLX weights or making network calls."""

from __future__ import annotations

from dataclasses import dataclass, field

from orca.config import OrcaConfig
from orca.models.local import GenerationResult, ToolCall
from orca.orchestrator import ApprovalDecision, DiveEvent, Orchestrator, Phase, PhaseState
from orca.privacy import PrivacyShield


class FakeLocalEngine:
    """Returns a scripted sequence of GenerationResults, one per call."""

    def __init__(self, script: list[GenerationResult]):
        self._script = list(script)
        self.calls = 0

    def generate(self, messages, tools=None, max_tokens=2048, on_token=None):
        result = self._script[min(self.calls, len(self._script) - 1)]
        self.calls += 1
        return result


class FakeAdvisor:
    name = "fake"
    model_id = "fake-model"

    def __init__(self, reply: str = "Here is advisor guidance."):
        self.reply = reply
        self.called_with: list[str] = []

    def stream(self, system, messages, max_tokens):
        self.called_with.append(messages[-1].content)
        yield self.reply

    def probe(self):
        return True, "fake"


def _config(policy: str = "ask") -> OrcaConfig:
    config = OrcaConfig()
    config.policy.escalation = policy
    return config


def test_no_tool_calls_stays_fully_local_and_skips_all_boundary_phases(tmp_path):
    engine = FakeLocalEngine([GenerationResult(text="Final answer, no tools needed.", tool_calls=[])])
    events: list[DiveEvent] = []

    orch = Orchestrator(
        root=tmp_path,
        config=_config(),
        local_engine=engine,
        shield=PrivacyShield(use_classifier=False),
        advisor=FakeAdvisor(),
        on_event=events.append,
    )
    result = orch.run("do a thing")

    assert result.final_text == "Final answer, no tools needed."
    assert result.escalated is False
    assert result.spans_masked_total == 0

    skipped_phases = {e.phase for e in events if e.state == PhaseState.SKIPPED}
    assert Phase.ASKING_CLOUD in skipped_phases
    assert Phase.MASKING in skipped_phases


def test_read_file_tool_call_then_final_answer(tmp_path):
    (tmp_path / "notes.txt").write_text("hello from disk")
    engine = FakeLocalEngine(
        [
            GenerationResult(
                text="",
                tool_calls=[ToolCall(name="read_file", arguments={"path": "notes.txt"}, raw="")],
            ),
            GenerationResult(text="The file says hello from disk.", tool_calls=[]),
        ]
    )
    events: list[DiveEvent] = []
    orch = Orchestrator(
        root=tmp_path,
        config=_config(),
        local_engine=engine,
        shield=PrivacyShield(use_classifier=False),
        advisor=FakeAdvisor(),
        on_event=events.append,
    )
    result = orch.run("what does notes.txt say?")
    assert "hello from disk" in result.final_text
    executing_events = [e for e in events if e.phase == Phase.EXECUTING and e.state == PhaseState.DONE]
    assert len(executing_events) == 1


def test_mutating_tool_call_skipped_without_yolo(tmp_path):
    engine = FakeLocalEngine(
        [
            GenerationResult(
                text="",
                tool_calls=[ToolCall(name="write_file", arguments={"path": "x.txt", "content": "hi"}, raw="")],
            ),
            GenerationResult(text="Done.", tool_calls=[]),
        ]
    )
    events: list[DiveEvent] = []
    orch = Orchestrator(
        root=tmp_path,
        config=_config(),
        local_engine=engine,
        shield=PrivacyShield(use_classifier=False),
        advisor=FakeAdvisor(),
        on_event=events.append,
        yolo=False,
    )
    orch.run("write a file")
    assert not (tmp_path / "x.txt").exists()
    skip_events = [e for e in events if e.state == PhaseState.SKIPPED and "confirmation" in e.detail]
    assert len(skip_events) == 1


def test_mutating_tool_call_executes_with_yolo(tmp_path):
    engine = FakeLocalEngine(
        [
            GenerationResult(
                text="",
                tool_calls=[ToolCall(name="write_file", arguments={"path": "x.txt", "content": "hi"}, raw="")],
            ),
            GenerationResult(text="Done.", tool_calls=[]),
        ]
    )
    orch = Orchestrator(
        root=tmp_path,
        config=_config(),
        local_engine=engine,
        shield=PrivacyShield(use_classifier=False),
        advisor=FakeAdvisor(),
        yolo=True,
    )
    orch.run("write a file")
    assert (tmp_path / "x.txt").read_text() == "hi"


def test_ask_advisor_masks_before_sending_and_restores_reply(tmp_path):
    advisor = FakeAdvisor(reply="Regarding <EMAIL_1>, everything looks fine.")
    engine = FakeLocalEngine(
        [
            GenerationResult(
                text="",
                tool_calls=[
                    ToolCall(
                        name="ask_advisor",
                        arguments={"question": "is this ok?", "context": "user email is jane@example.com"},
                        raw="",
                    )
                ],
            ),
            GenerationResult(text="Advisor confirmed it's fine.", tool_calls=[]),
        ]
    )
    orch = Orchestrator(
        root=tmp_path,
        config=_config(policy="ask"),
        local_engine=engine,
        shield=PrivacyShield(use_classifier=False),
        advisor=advisor,
        on_approval=lambda req: ApprovalDecision(approved=True),
    )
    result = orch.run("check my email config")

    # The real email must never appear in what was sent to the advisor.
    assert all("jane@example.com" not in sent for sent in advisor.called_with)
    assert result.escalated is True
    assert result.spans_masked_total == 1


def test_ask_advisor_declined_by_user_stays_local(tmp_path):
    advisor = FakeAdvisor()
    engine = FakeLocalEngine(
        [
            GenerationResult(
                text="",
                tool_calls=[
                    ToolCall(name="ask_advisor", arguments={"question": "q", "context": "jane@example.com"}, raw="")
                ],
            ),
            GenerationResult(text="Answered without cloud help.", tool_calls=[]),
        ]
    )
    orch = Orchestrator(
        root=tmp_path,
        config=_config(policy="ask"),
        local_engine=engine,
        shield=PrivacyShield(use_classifier=False),
        advisor=advisor,
        on_approval=lambda req: ApprovalDecision(approved=False),
    )
    result = orch.run("check my email config")
    assert result.escalated is False
    assert advisor.called_with == []


def test_ask_advisor_disabled_by_never_policy(tmp_path):
    advisor = FakeAdvisor()
    engine = FakeLocalEngine(
        [
            GenerationResult(
                text="",
                tool_calls=[
                    ToolCall(name="ask_advisor", arguments={"question": "q", "context": "ctx"}, raw="")
                ],
            ),
            GenerationResult(text="Local-only answer.", tool_calls=[]),
        ]
    )
    orch = Orchestrator(
        root=tmp_path,
        config=_config(policy="never"),
        local_engine=engine,
        shield=PrivacyShield(use_classifier=False),
        advisor=advisor,
    )
    result = orch.run("anything")
    assert result.escalated is False
    assert advisor.called_with == []
