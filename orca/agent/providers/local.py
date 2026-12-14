"""Local provider: the on-device MLX model as an offline agent driver.

Nothing leaves the machine. The model is loaded once per session and reused.
Tool calls use the model's own chat template (Hermes-style `<tool_call>`),
parsed here — see `orca.models.local`.
"""

from __future__ import annotations

from orca.agent.providers.base import StatusSink, TextSink, ToolCall, ToolResultMsg, Turn, tool_schema_openai
from orca.agent.tools import TOOL_SPECS
from orca.models import registry as model_registry
from orca.models.local import LocalEngine, parse_tool_calls, strip_tool_calls

_HIDDEN = (("<think>", "</think>"), ("<tool_call>", "</tool_call>"))


class _VisibleFilter:
    """Streams only user-visible text: hides <think> and <tool_call> blocks,
    even when a tag is split across token chunks."""

    def __init__(self, sink: TextSink) -> None:
        self.sink = sink
        self.buf = ""
        self.closing: str | None = None

    def feed(self, chunk: str) -> None:
        self.buf += chunk
        while True:
            if self.closing:
                i = self.buf.find(self.closing)
                if i == -1:
                    self.buf = self.buf[-len(self.closing):]  # keep a possible partial close tag
                    return
                self.buf = self.buf[i + len(self.closing):]
                self.closing = None
                continue
            hits = [(self.buf.find(o), o, c) for o, c in _HIDDEN if self.buf.find(o) != -1]
            if hits:
                i, o, c = min(hits)
                if i:
                    self.sink(self.buf[:i])
                self.buf = self.buf[i + len(o):]
                self.closing = c
                continue
            # hold back a suffix that might be the start of an open tag
            keep = 0
            for o, _ in _HIDDEN:
                for n in range(min(len(o) - 1, len(self.buf)), 0, -1):
                    if self.buf.endswith(o[:n]):
                        keep = max(keep, n)
                        break
            emit, self.buf = self.buf[: len(self.buf) - keep], self.buf[len(self.buf) - keep:]
            if emit:
                self.sink(emit)
            return

    def flush(self) -> None:
        if not self.closing and self.buf:
            self.sink(self.buf)
        self.buf = ""


class LocalProvider:
    name = "local"
    is_remote = False

    def __init__(self, model: str, system: str) -> None:
        self.model = model
        self.system = system
        self.messages: list[dict] = [{"role": "system", "content": system}]
        self.engine = LocalEngine(model)

    def checkpoint(self) -> int:
        return len(self.messages)

    def rollback(self, mark: int) -> None:
        del self.messages[mark:]

    def reset(self) -> None:
        self.messages = [{"role": "system", "content": self.system}]

    def probe(self) -> tuple[bool, str]:
        spec = model_registry.get_spec(self.model)
        if spec and model_registry.is_downloaded(spec):
            return True, "model ready"
        return False, "not downloaded — run `orca models pull balanced`"

    def add_user(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})

    def add_tool_results(self, results: list[ToolResultMsg]) -> None:
        for r in results:
            self.messages.append({"role": "tool", "content": f"Error: {r.text}" if r.is_error else r.text})

    def run_turn(self, on_text: TextSink, on_status: StatusSink) -> Turn:
        view = _VisibleFilter(on_text)
        if not self.engine.is_loaded:
            on_status("loading the local model")
        result = self.engine.generate(
            self.messages,
            tools=[tool_schema_openai(s) for s in TOOL_SPECS],
            max_tokens=4096,
            on_token=view.feed,
        )
        view.flush()
        self.messages.append({"role": "assistant", "content": result.text})
        calls = [
            ToolCall(id=f"local_{i}", name=c.name, input=c.arguments) for i, c in enumerate(result.tool_calls)
        ]
        return Turn(
            text=strip_tool_calls(result.text),
            tool_calls=calls,
            stop_reason="tool_use" if calls else "end_turn",
        )
