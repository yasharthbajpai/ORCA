"""Provider adapters against fake SDK streams: no network, no keys."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace as NS

import pytest

from orca.agent.providers.base import ProviderError, ToolResultMsg
from orca.config import OrcaConfig


def sinks():
    text: list[str] = []
    status: list[str] = []
    return text, status, text.append, status.append


# --- Anthropic -----------------------------------------------------------------


class FakeAnthropicStream:
    def __init__(self, events, final):
        self.events, self.final = events, final

    def __iter__(self):
        return iter(self.events)

    def get_final_message(self):
        return self.final


def test_anthropic_turn_with_tool_call_and_native_blocks(monkeypatch):
    from orca.agent.providers.anthropic import AnthropicProvider

    captured = {}
    text_block = NS(type="text", text="Looking now.")
    tool_block = NS(type="tool_use", id="tu_1", name="Read", input={"file_path": "a.py"})
    final = NS(content=[text_block, tool_block], stop_reason="tool_use")
    events = [NS(type="text", text="Looking now."), NS(type="content_block_start", content_block=tool_block)]

    class Messages:
        @contextmanager
        def stream(self, **kw):
            captured.update(kw)
            yield FakeAnthropicStream(events, final)

    p = AnthropicProvider("claude-sonnet-5-5", "SYS")
    p._client = NS(beta=NS(messages=Messages()))
    p.add_user("hi")
    text, status, on_text, on_status = sinks()
    turn = p.run_turn(on_text, on_status)

    assert turn.stop_reason == "tool_use" and turn.text == "Looking now."
    assert turn.tool_calls[0].name == "Read" and turn.tool_calls[0].input == {"file_path": "a.py"}
    assert text == ["Looking now."] and status == ["preparing Read"]
    assert p.messages[-1] == {"role": "assistant", "content": final.content}  # blocks stored untouched
    assert captured["model"] == "claude-sonnet-5-5"
    assert captured["output_config"] == {"effort": "medium"} and captured["fallbacks"] == "default"
    assert all(t["eager_input_streaming"] for t in captured["tools"])

    p.add_tool_results([ToolResultMsg("tu_1", "Read", "ok", False), ToolResultMsg("tu_2", "Read", "bad", True)])
    last = p.messages[-1]
    assert last["role"] == "user" and [b["tool_use_id"] for b in last["content"]] == ["tu_1", "tu_2"]
    assert last["content"][1]["is_error"] is True


def test_anthropic_older_model_gets_no_modern_params():
    from orca.agent.providers.anthropic import AnthropicProvider

    params = AnthropicProvider("claude-haiku-4-5", "S")._params()
    assert "output_config" not in params and "fallbacks" not in params
    haiku5 = AnthropicProvider("claude-haiku-5-5", "S")._params()
    assert "output_config" in haiku5 and "fallbacks" not in haiku5


def test_anthropic_refusal_notice():
    from orca.agent.providers.anthropic import AnthropicProvider

    final = NS(content=[NS(type="text", text="")], stop_reason="refusal", stop_details=NS(explanation="policy", category="cyber"))

    class Messages:
        @contextmanager
        def stream(self, **kw):
            yield FakeAnthropicStream([], final)

    p = AnthropicProvider("claude-sonnet-5-5", "S")
    p._client = NS(beta=NS(messages=Messages()))
    turn = p.run_turn(lambda t: None, lambda s: None)
    assert turn.stop_reason == "refusal" and "policy" in turn.notice


# --- Bedrock -------------------------------------------------------------------


def test_bedrock_assembles_tool_use_from_stream_events():
    from orca.agent.providers.bedrock import BedrockProvider

    events = [
        {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "Let me check."}}},
        {"contentBlockStart": {"contentBlockIndex": 1, "start": {"toolUse": {"toolUseId": "t1", "name": "Grep"}}}},
        {"contentBlockDelta": {"contentBlockIndex": 1, "delta": {"toolUse": {"input": '{"pattern":'}}}},
        {"contentBlockDelta": {"contentBlockIndex": 1, "delta": {"toolUse": {"input": ' "foo"}'}}}},
        {"messageStop": {"stopReason": "tool_use"}},
    ]
    seen = {}

    class Client:
        def converse_stream(self, **kw):
            seen.update(kw)
            return {"stream": events}

    p = BedrockProvider(OrcaConfig(provider="bedrock"), "SYS")
    p._rt = Client()
    p.add_user("find foo")
    text, status, on_text, on_status = sinks()
    turn = p.run_turn(on_text, on_status)
    assert turn.stop_reason == "tool_use" and turn.text == "Let me check."
    assert turn.tool_calls[0].input == {"pattern": "foo"} and status == ["preparing Grep"]
    assert seen["modelId"] == "us.anthropic.claude-sonnet-5-5"
    assert "temperature" not in seen["inferenceConfig"]
    assert p.messages[-1]["content"][1]["toolUse"]["toolUseId"] == "t1"

    p.add_tool_results([ToolResultMsg("t1", "Grep", "a.py:1:foo", False)])
    result = p.messages[-1]["content"][0]["toolResult"]
    assert result["toolUseId"] == "t1" and result["status"] == "success"
    # roles must alternate: a new user message folds into the trailing user turn
    p.add_user("thanks")
    assert p.messages[-1]["role"] == "user" and len(p.messages[-1]["content"]) == 2


def test_bedrock_errors_are_plain_english():
    from orca.agent.providers.bedrock import BedrockProvider

    class Denied(Exception):
        response = {"Error": {"Code": "AccessDeniedException"}}

    class Client:
        def converse_stream(self, **kw):
            raise Denied("nope")

    p = BedrockProvider(OrcaConfig(provider="bedrock"), "S")
    p._rt = Client()
    p.add_user("x")
    with pytest.raises(ProviderError, match="Model access"):
        p.run_turn(lambda t: None, lambda s: None)


# --- OpenAI / OpenRouter ---------------------------------------------------------


def chunk(content=None, calls=None, finish=None):
    return NS(choices=[NS(delta=NS(content=content, tool_calls=calls), finish_reason=finish)])


def tc(index, id=None, name=None, args=None):
    return NS(index=index, id=id, function=NS(name=name, arguments=args))


def test_openai_assembles_streamed_tool_calls():
    from orca.agent.providers.openai import OpenAIProvider

    stream = [
        chunk(content="Checking"),
        chunk(calls=[tc(0, id="c1", name="Read", args='{"file_')]),
        chunk(calls=[tc(0, args='path": "a.py"}')]),
        chunk(finish="tool_calls"),
    ]
    seen = {}

    class Completions:
        def create(self, **kw):
            seen.update(kw)
            return iter(stream)

    p = OpenAIProvider("gpt-6-luna", "SYS")
    p._client = NS(chat=NS(completions=Completions()))
    p.add_user("read a.py")
    text, status, on_text, on_status = sinks()
    turn = p.run_turn(on_text, on_status)
    assert turn.stop_reason == "tool_use" and turn.tool_calls[0].input == {"file_path": "a.py"}
    assert seen["model"] == "gpt-6-luna" and seen["messages"][0] == {"role": "system", "content": "SYS"}
    assert seen["tools"][0]["function"]["name"] == "Read"
    assistant = p.messages[-1]
    assert assistant["tool_calls"][0]["function"]["arguments"] == '{"file_path": "a.py"}'
    p.add_tool_results([ToolResultMsg("c1", "Read", "boom", True)])
    assert p.messages[-1] == {"role": "tool", "tool_call_id": "c1", "content": "Error: boom"}


def test_openrouter_uses_its_own_name_and_key(monkeypatch):
    from orca.agent.factory import build_provider

    p = build_provider(OrcaConfig(provider="openrouter"), "S")
    assert p.name == "openrouter" and p.base_url.startswith("https://openrouter.ai")
    assert p.model == "anthropic/claude-sonnet-5.5"


# --- Gemini --------------------------------------------------------------------


def test_gemini_function_calls_and_results():
    from google.genai import types

    from orca.agent.providers.gemini import GeminiProvider

    parts = [
        types.Part(text="On it."),
        types.Part(function_call=types.FunctionCall(name="Glob", args={"pattern": "*.py"})),
    ]
    chunks = [NS(candidates=[NS(content=NS(parts=parts), finish_reason=None)])]
    seen = {}

    class Models:
        def generate_content_stream(self, **kw):
            seen.update(kw)
            return iter(chunks)

    p = GeminiProvider("gemini-4-hydrogen", "SYS")
    p._client = NS(models=Models())
    p.add_user("list python files")
    text, status, on_text, on_status = sinks()
    turn = p.run_turn(on_text, on_status)
    assert turn.stop_reason == "tool_use" and turn.text == "On it."
    assert turn.tool_calls[0].name == "Glob" and turn.tool_calls[0].input == {"pattern": "*.py"}
    cfg = seen["config"]
    assert cfg.automatic_function_calling.disable is True and cfg.system_instruction == "SYS"
    assert p.contents[-1].role == "model" and len(p.contents[-1].parts) == 2  # parts kept as received

    p.add_tool_results([ToolResultMsg(turn.tool_calls[0].id, "Glob", "a.py", False)])
    fr = p.contents[-1].parts[0].function_response
    assert fr.name == "Glob" and fr.response == {"output": "a.py"}


def test_gemini_blocked_response_is_a_refusal():
    from google.genai import types

    from orca.agent.providers.gemini import GeminiProvider

    chunks = [NS(candidates=[NS(content=NS(parts=[types.Part(text="")]), finish_reason=NS(name="SAFETY"))])]
    p = GeminiProvider("gemini-4-hydrogen", "S")
    p._client = NS(models=NS(generate_content_stream=lambda **kw: iter(chunks)))
    p.add_user("x")
    assert p.run_turn(lambda t: None, lambda s: None).stop_reason == "refusal"


# --- Local ---------------------------------------------------------------------


def test_local_provider_hides_think_and_tool_markup_and_parses_calls():
    from orca.agent.providers.local import LocalProvider
    from orca.models.local import GenerationResult, ToolCall as LocalCall

    raw = '<think>plan</think>Reading.<tool_call>{"name": "Read", "arguments": {"file_path": "a.py"}}</tool_call>'

    class Engine:
        is_loaded = True

        def generate(self, messages, tools=None, max_tokens=0, on_token=None, **kw):
            for i in range(0, len(raw), 7):
                on_token(raw[i : i + 7])
            return GenerationResult(text=raw, tool_calls=[LocalCall("Read", {"file_path": "a.py"}, "")])

    p = LocalProvider("mlx-community/Qwen3-8B-4bit", "SYS")
    p.engine = Engine()
    p.add_user("read it")
    text, status, on_text, on_status = sinks()
    turn = p.run_turn(on_text, on_status)
    assert "".join(text) == "Reading." and turn.text == "Reading."
    assert turn.tool_calls[0].input == {"file_path": "a.py"} and turn.stop_reason == "tool_use"
    p.add_tool_results([ToolResultMsg("local_0", "Read", "x", False)])
    assert p.messages[-1] == {"role": "tool", "content": "x"}


def test_anthropic_retries_plain_when_optional_params_rejected():
    import anthropic

    from orca.agent.providers.anthropic import AnthropicProvider

    calls = []
    final = NS(content=[NS(type="text", text="ok")], stop_reason="end_turn")

    class Messages:
        @contextmanager
        def stream(self, **kw):
            calls.append(kw)
            if "fallbacks" in kw or "output_config" in kw or "cache_control" in kw:
                request = __import__("httpx").Request("POST", "https://x")
                response = __import__("httpx").Response(400, request=request)
                raise anthropic.BadRequestError("unknown parameter", response=response, body=None)
            yield FakeAnthropicStream([], final)

    p = AnthropicProvider("claude-sonnet-5-5", "S")
    p._client = NS(beta=NS(messages=Messages()))
    p.add_user("hi")
    assert p.run_turn(lambda t: None, lambda s: None).text == "ok"
    assert len(calls) == 2 and "fallbacks" not in calls[1] and not any("eager_input_streaming" in t for t in calls[1]["tools"])
    # and the plain request keeps being used afterwards
    p.messages.append({"role": "user", "content": "again"})
    p.run_turn(lambda t: None, lambda s: None)
    assert "fallbacks" not in calls[2]
