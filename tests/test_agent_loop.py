"""Agent loop tests with a scripted fake provider — no network, no models."""

from __future__ import annotations

import pytest

from orca.agent.loop import AgentHooks, AgentSession, Decision
from orca.agent.providers.base import ProviderError, ToolCall, ToolResultMsg, Turn
from orca.agent.tools import ToolExecutor
from orca.privacy import PrivacyShield
from orca.privacy.gateway import PrivacyGateway


class FakeProvider:
    name = "fake"
    model = "fake-1"

    def __init__(self, script, remote=True):
        self.script = list(script)
        self.is_remote = remote
        self.messages: list = []
        self.seen_user: list[str] = []

    def checkpoint(self):
        return len(self.messages)

    def rollback(self, mark):
        del self.messages[mark:]

    def reset(self):
        self.messages = []

    def probe(self):
        return True, "ok"

    def add_user(self, text):
        self.messages.append(("user", text))
        self.seen_user.append(text)

    def add_tool_results(self, results):
        self.messages.append(("results", results))

    def run_turn(self, on_text, on_status):
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        if step.text:
            on_text(step.text)
        self.messages.append(("assistant", step))
        return step


class Hooks(AgentHooks):
    def __init__(self, decision=None):
        self.decision = decision or Decision(allow=True)
        self.text: list[str] = []
        self.tools: list[str] = []
        self.asked: list[str] = []
        self.denied = 0
        self.errors: list[str] = []

    def on_text(self, chunk):
        self.text.append(chunk)

    def on_tool_done(self, call, label, outcome, masked):
        self.tools.append(f"{call.name}:{label}:{masked}")

    def on_tool_denied(self, call, label):
        self.denied += 1

    def on_error(self, message):
        self.errors.append(message)

    def ask_permission(self, name, label, preview, warning):
        self.asked.append(name)
        return self.decision


def make(tmp_path, script, hooks=None, remote=True, yolo=False):
    gw = PrivacyGateway(tmp_path, PrivacyShield(use_classifier=False))
    provider = FakeProvider(script, remote)
    hooks = hooks or Hooks()
    return AgentSession(provider, ToolExecutor(tmp_path, gw), gw, hooks, yolo=yolo), provider, hooks


def call(name, **inp):
    return Turn(text="", tool_calls=[ToolCall(id=f"id_{name}", name=name, input=inp)], stop_reason="tool_use")


def test_plain_answer(tmp_path):
    session, _, hooks = make(tmp_path, [Turn(text="Hi there.")])
    result = session.ask("hello")
    assert result.text == "Hi there." and result.steps == 1 and not result.error
    assert "".join(hooks.text) == "Hi there."


def test_read_tool_then_answer(tmp_path):
    (tmp_path / "a.txt").write_text("hello\n")
    session, provider, hooks = make(tmp_path, [call("Read", file_path="a.txt"), Turn(text="It says hello.")])
    result = session.ask("what's in a.txt?")
    assert result.text == "It says hello."
    assert hooks.tools == ["Read:a.txt:0"]
    results = provider.messages[2][1]
    assert "hello" in results[0].text and not results[0].is_error


def test_secret_in_prompt_is_masked_before_sending(tmp_path):
    session, provider, _ = make(tmp_path, [Turn(text="ok")])
    session.ask("my key is sk-abcdefghijklmnopqrstuvwxyz123456 please remember")
    assert "sk-abcdefghijklmnopqrstuvwxyz123456" not in provider.seen_user[0]
    assert "<API_KEY_1>" in provider.seen_user[0]


def test_local_provider_is_not_masked(tmp_path):
    session, provider, _ = make(tmp_path, [Turn(text="ok")], remote=False)
    session.ask("mail me at a@b.com")
    assert provider.seen_user[0] == "mail me at a@b.com"


def test_env_file_values_never_reach_the_model(tmp_path):
    (tmp_path / ".env").write_text("STRIPE_KEY=sk_live_supersecret123\nDEBUG=1\n")
    session, provider, hooks = make(tmp_path, [call("Read", file_path=".env"), Turn(text="done")])
    result = session.ask("read my env")
    sent = provider.messages[2][1][0].text
    assert "sk_live_supersecret123" not in sent and "STRIPE_KEY" in sent
    assert result.withheld == 1


def test_known_secret_masked_in_other_files_and_restored_in_edits(tmp_path):
    (tmp_path / ".env").write_text("TOKEN=abcd1234efgh5678\n")
    (tmp_path / "cfg.py").write_text('TOKEN = "abcd1234efgh5678"\n')
    session, provider, _ = make(
        tmp_path,
        [
            call("Read", file_path="cfg.py"),
            call("Edit", file_path="cfg.py", old_string='"<ENV_1>"', new_string='"<ENV_1>"  # rotate'),
            Turn(text="done"),
        ],
    )
    session.ask("tag the token line")
    read_result = provider.messages[2][1][0].text
    assert "abcd1234efgh5678" not in read_result and "<ENV_1>" in read_result
    assert (tmp_path / "cfg.py").read_text() == 'TOKEN = "abcd1234efgh5678"  # rotate\n'


def test_mutating_tool_asks_and_denied_call_does_not_run(tmp_path):
    hooks = Hooks(Decision(allow=False, feedback="use a different name"))
    session, provider, _ = make(tmp_path, [call("Write", file_path="x.txt", content="hi"), Turn(text="ok")], hooks)
    session.ask("write x")
    assert hooks.asked == ["Write"] and hooks.denied == 1
    assert not (tmp_path / "x.txt").exists()
    declined = provider.messages[2][1][0]
    assert declined.is_error and "use a different name" in declined.text


def test_allow_for_session_asks_only_once(tmp_path):
    hooks = Hooks(Decision(allow=True, remember=True))
    script = [call("Write", file_path="a.txt", content="1"), call("Write", file_path="b.txt", content="2"), Turn(text="ok")]
    session, _, _ = make(tmp_path, script, hooks)
    session.ask("write two files")
    assert hooks.asked == ["Write"]
    assert (tmp_path / "a.txt").exists() and (tmp_path / "b.txt").exists()


def test_yolo_skips_prompts(tmp_path):
    hooks = Hooks()
    session, _, _ = make(tmp_path, [call("Write", file_path="a.txt", content="1"), Turn(text="ok")], hooks, yolo=True)
    session.ask("write")
    assert hooks.asked == [] and (tmp_path / "a.txt").exists()


def test_bash_touching_env_withholds_output(tmp_path):
    (tmp_path / ".env").write_text("K=topsecretvalue\n")
    hooks = Hooks()
    session, provider, _ = make(tmp_path, [call("Bash", command="cat .env"), Turn(text="ok")], hooks, yolo=True)
    session.ask("cat it")
    assert "topsecretvalue" not in provider.messages[2][1][0].text


def test_provider_error_rolls_back_history(tmp_path):
    session, provider, hooks = make(tmp_path, [ProviderError("boom")])
    result = session.ask("hi")
    assert result.error == "boom" and hooks.errors == ["boom"]
    assert provider.messages == []


def test_ctrl_c_during_tool_closes_pending_calls(tmp_path):
    class Boom(AgentHooks):
        def ask_permission(self, *a):
            raise KeyboardInterrupt

    two = Turn(
        text="",
        tool_calls=[ToolCall("1", "Write", {"file_path": "a", "content": "x"}), ToolCall("2", "Write", {"file_path": "b", "content": "y"})],
        stop_reason="tool_use",
    )
    session, provider, _ = make(tmp_path, [two], Boom())
    result = session.ask("go")
    assert result.interrupted
    closed = provider.messages[-1][1]
    assert [r.call_id for r in closed] == ["1", "2"] and all(r.is_error for r in closed)


def test_step_cap(tmp_path, monkeypatch):
    monkeypatch.setattr("orca.agent.loop.MAX_STEPS", 3)
    script = [call("Glob", pattern="*") for _ in range(5)]
    session, _, hooks = make(tmp_path, script)
    result = session.ask("loop forever")
    assert "3 steps" in result.error


def test_placeholders_restored_in_streamed_text(tmp_path):
    session, provider, hooks = make(tmp_path, [Turn(text="x")])
    session.ask("my email is dev@example.com")
    provider.script = [Turn(text="I'll write to <EMAIL_1> now")]
    result = session.ask("go")
    assert result.text == "I'll write to dev@example.com now"
    assert "".join(hooks.text).endswith("I'll write to dev@example.com now")


def test_provider_switch_reset_clears_history_and_vault(tmp_path):
    session, provider, _ = make(tmp_path, [Turn(text="x")])
    session.ask("mail dev@example.com")
    session.reset()
    assert provider.messages == [] and len(session.gateway.shield.vault) == 0


def test_classifier_only_runs_on_what_the_user_typed(tmp_path):
    """Tool output (code, logs) must not go through the small model: slow and noisy."""
    calls = []

    class SpyShield(PrivacyShield):
        def detect(self, text, *, narrative=True):
            calls.append(narrative)
            return super().detect(text, narrative=narrative)

    (tmp_path / "a.txt").write_text("hello\n")
    gw = PrivacyGateway(tmp_path, SpyShield(use_classifier=False))
    provider = FakeProvider([call("Read", file_path="a.txt"), Turn(text="ok")])
    AgentSession(provider, ToolExecutor(tmp_path, gw), gw, Hooks()).ask("what is in a.txt?")
    assert calls[0] is True and all(c is False for c in calls[1:])
