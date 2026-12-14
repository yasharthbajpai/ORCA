"""The local MLX driver engine.

Deliberately does NOT use `mlx_lm.server` with server-side tool-call
parsing. Instead, tool schemas are passed straight into the model's own
chat template (Qwen3-family templates ship Hermes-style tool use), and the
emitted `<tool_call>{...}</tool_call>` blocks are parsed here, in the
harness. That keeps tool *authority* in the orchestrator, not in the model
server — which is the whole point of the privacy shield: the model can
*propose* a tool call, but the harness decides whether to execute it.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Iterator

# Downloads are explicit (`orca models pull` / `orca init`); chat must never
# spam progress bars. Set before huggingface_hub / mlx_lm are first used.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)

MAX_MALFORMED_RETRIES = 2


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    raw: str


@dataclass
class GenerationResult:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    malformed_attempts: int = 0


class ToolCallParseError(Exception):
    def __init__(self, raw_fragment: str, cause: Exception):
        super().__init__(f"Malformed tool call JSON: {cause}")
        self.raw_fragment = raw_fragment
        self.cause = cause


def parse_tool_calls(text: str) -> list[ToolCall]:
    """Extract Hermes-style `<tool_call>{...}</tool_call>` blocks.

    Raises ToolCallParseError on the first block that isn't valid JSON, so
    the caller can decide to retry with the parse error fed back to the
    model, per the plan's bounded-retry policy.
    """
    calls: list[ToolCall] = []
    for match in _TOOL_CALL_RE.finditer(text):
        fragment = match.group(1)
        try:
            payload = json.loads(fragment)
        except json.JSONDecodeError as exc:
            raise ToolCallParseError(fragment, exc) from exc
        name = payload.get("name") or payload.get("tool") or ""
        arguments = payload.get("arguments") or payload.get("parameters") or {}
        if not isinstance(arguments, dict):
            arguments = {"value": arguments}
        calls.append(ToolCall(name=name, arguments=arguments, raw=fragment))
    return calls


_THINK_RE = re.compile(r"<think>.*?(?:</think>|\Z)", re.DOTALL)


def strip_thinking(text: str) -> str:
    """Remove `<think>...</think>` reasoning blocks (including an unterminated one)."""
    return _THINK_RE.sub("", text).strip()


def strip_tool_calls(text: str) -> str:
    """Return the prose portion of a generation, with tool-call blocks removed."""
    return strip_thinking(_TOOL_CALL_RE.sub("", text))


class LocalEngine:
    """Thin wrapper around `mlx_lm` load/generate for a single resident model.

    Only one driver model is resident at a time on a 16GB machine — loading
    a new one via `switch_model` releases the old one first.
    """

    def __init__(self, repo_id: str) -> None:
        self.repo_id = repo_id
        self._model = None
        self._tokenizer = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        from mlx_lm import load

        # If the weights are already cached, load from the local snapshot:
        # no network round-trip, no "Fetching N files" output.
        source = self.repo_id
        try:
            from huggingface_hub import snapshot_download

            source = snapshot_download(self.repo_id, local_files_only=True)
        except Exception:
            pass
        self._model, self._tokenizer = load(source)

    def unload(self) -> None:
        self._model = None
        self._tokenizer = None
        try:
            import mlx.core as mx

            mx.clear_cache()
        except Exception:
            pass

    def switch_model(self, new_repo_id: str) -> None:
        self.unload()
        self.repo_id = new_repo_id
        self.load()

    def _build_prompt(
        self, messages: list[dict], tools: list[dict] | None, enable_thinking: bool | None = None
    ) -> str:
        kwargs: dict[str, Any] = {"add_generation_prompt": True}
        if tools:
            kwargs["tools"] = tools
        if enable_thinking is not None:
            kwargs["enable_thinking"] = enable_thinking
        return self._tokenizer.apply_chat_template(messages, **kwargs)

    def stream(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        max_tokens: int = 2048,
        enable_thinking: bool | None = None,
    ) -> Iterator[str]:
        """Stream raw text chunks from the model. Tool-call parsing happens
        on the accumulated text after the stream completes, via `generate`."""
        from mlx_lm import stream_generate

        if not self.is_loaded:
            self.load()

        prompt = self._build_prompt(messages, tools, enable_thinking)
        for response in stream_generate(self._model, self._tokenizer, prompt, max_tokens=max_tokens):
            yield response.text

    def generate(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        max_tokens: int = 2048,
        on_token=None,
        enable_thinking: bool | None = None,
    ) -> GenerationResult:
        """Generate a full response and parse tool calls, retrying a bounded
        number of times if the model emits malformed tool-call JSON.

        Off-the-shelf 4-bit driver models will occasionally emit invalid
        JSON inside a tool_call block. Rather than crash the loop, we feed
        the parse error back to the model as a corrective user turn and
        retry, bounded by MAX_MALFORMED_RETRIES.
        """
        attempt_messages = list(messages)
        malformed_attempts = 0

        while True:
            chunks = []
            for chunk in self.stream(
                attempt_messages, tools=tools, max_tokens=max_tokens, enable_thinking=enable_thinking
            ):
                chunks.append(chunk)
                if on_token:
                    on_token(chunk)
            text = "".join(chunks)

            try:
                calls = parse_tool_calls(text)
            except ToolCallParseError as exc:
                malformed_attempts += 1
                if malformed_attempts > MAX_MALFORMED_RETRIES:
                    # Give up gracefully: return the raw text with no tool
                    # calls rather than raising out of the agent loop.
                    return GenerationResult(text=text, tool_calls=[], malformed_attempts=malformed_attempts)
                attempt_messages = attempt_messages + [
                    {"role": "assistant", "content": text},
                    {
                        "role": "user",
                        "content": (
                            "Your last tool_call was not valid JSON: "
                            f"{exc.cause}. Re-emit it as a single, valid "
                            "<tool_call>{...}</tool_call> block."
                        ),
                    },
                ]
                continue

            return GenerationResult(text=text, tool_calls=calls, malformed_attempts=malformed_attempts)
