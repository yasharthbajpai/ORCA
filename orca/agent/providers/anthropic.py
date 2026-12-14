"""Anthropic adapter: the official SDK, streaming, native content blocks."""

from __future__ import annotations

import re

from orca.agent.providers.base import ProviderError, StatusSink, TextSink, ToolCall, ToolResultMsg, Turn
from orca.agent.tools import TOOL_SPECS
from orca.config import get_credential

_MODERN = re.compile(r"^claude-(sonnet|opus|haiku|fable|mythos)-(5|4-[6-9])")
_FALLBACK_OK = re.compile(r"^claude-(sonnet|opus|fable|mythos)-5")
_FALLBACK_BETA = "server-side-fallback-2026-07-01"


class AnthropicProvider:
    name = "anthropic"
    is_remote = True

    def __init__(self, model: str, system: str) -> None:
        self.model = model
        self.system = system
        self.messages: list[dict] = []
        self._client = None
        self._plain = False  # set if the API rejects the optional parameters

    def checkpoint(self) -> int:
        return len(self.messages)

    def rollback(self, mark: int) -> None:
        del self.messages[mark:]

    def reset(self) -> None:
        self.messages = []

    def probe(self) -> tuple[bool, str]:
        if get_credential("anthropic"):
            return True, "key ready"
        try:
            import os
            if os.environ.get("ANTHROPIC_AUTH_TOKEN"):
                return True, "token ready"
        except Exception:
            pass
        return False, "no key"

    def _get_client(self):
        if self._client is None:
            import anthropic

            key = get_credential("anthropic")
            self._client = anthropic.Anthropic(api_key=key) if key else anthropic.Anthropic()
        return self._client

    def add_user(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})

    def add_tool_results(self, results: list[ToolResultMsg]) -> None:
        self.messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": r.call_id, "content": r.text, "is_error": r.is_error}
                    for r in results
                ],
            }
        )

    def _params(self) -> dict:
        params: dict = {
            "model": self.model,
            "max_tokens": 64000,
            "system": self.system,
            "messages": self.messages,
            "tools": [dict(s) if self._plain else {**s, "eager_input_streaming": True} for s in TOOL_SPECS],
        }
        if self._plain:
            # Safety net: only the essentials, in case a newer optional parameter is rejected.
            return params
        params["cache_control"] = {"type": "ephemeral"}
        if _MODERN.match(self.model):
            heavy = self.model.startswith(("claude-fable", "claude-mythos"))
            params["output_config"] = {"effort": "high" if heavy else "medium"}
        if _FALLBACK_OK.match(self.model):
            params["betas"] = [_FALLBACK_BETA]
            params["fallbacks"] = "default"
        return params

    def _stream_once(self, client, on_text: TextSink, on_status: StatusSink):
        with client.beta.messages.stream(**self._params()) as stream:
            for event in stream:
                if event.type == "text":
                    on_text(event.text)
                elif event.type == "content_block_start":
                    block = event.content_block
                    if getattr(block, "type", "") == "tool_use":
                        on_status(f"preparing {block.name}")
            return stream.get_final_message()

    def run_turn(self, on_text: TextSink, on_status: StatusSink) -> Turn:
        import anthropic

        try:
            client = self._get_client()
            try:
                msg = self._stream_once(client, on_text, on_status)
            except anthropic.BadRequestError:
                if self._plain:
                    raise
                # Maybe an optional parameter isn't accepted for this model or account.
                # Retry once with just the essentials, and keep doing so.
                self._plain = True
                msg = self._stream_once(client, on_text, on_status)
        except TypeError as exc:
            if "authentication" in str(exc).lower():
                raise ProviderError("No Anthropic key found. Run `orca init`, or export ANTHROPIC_API_KEY.") from exc
            raise
        except anthropic.AuthenticationError as exc:
            raise ProviderError("Anthropic rejected the API key. Run `orca init` to set a new one.") from exc
        except anthropic.BadRequestError as exc:
            raise ProviderError(f"Anthropic rejected the request: {exc.message}") from exc
        except anthropic.NotFoundError as exc:
            raise ProviderError(f"Model '{self.model}' wasn't found. Pick another with /model.") from exc
        except anthropic.RateLimitError as exc:
            raise ProviderError("Rate limited by Anthropic. Wait a moment and try again.", retryable=True) from exc
        except anthropic.APIConnectionError as exc:
            raise ProviderError("Couldn't reach Anthropic. Check your connection.", retryable=True) from exc
        except anthropic.APIStatusError as exc:
            raise ProviderError(f"Anthropic error ({exc.status_code}): {exc.message}") from exc

        self.messages.append({"role": "assistant", "content": msg.content})

        text = "".join(b.text for b in msg.content if b.type == "text")
        calls = [ToolCall(id=b.id, name=b.name, input=dict(b.input)) for b in msg.content if b.type == "tool_use"]
        notice = ""
        for b in msg.content:
            if b.type == "fallback":
                notice = f"{b.from_.model} declined; {b.to.model} continued"
        stop = msg.stop_reason or "end_turn"
        if stop == "refusal":
            details = getattr(msg, "stop_details", None)
            why = getattr(details, "explanation", None) or getattr(details, "category", None) or "a safety policy"
            notice = f"The model declined this request ({why})."
        return Turn(text=text, tool_calls=calls, stop_reason=stop, notice=notice)
