"""OpenAI adapter (and OpenRouter, which speaks the same protocol):
Chat Completions streaming with native tool calls, via the official SDK."""

from __future__ import annotations

import json

from orca.agent.providers.base import (
    ProviderError, StatusSink, TextSink, ToolCall, ToolResultMsg, Turn, tool_schema_openai,
)
from orca.agent.tools import TOOL_SPECS
from orca.config import env_var_hint, get_credential

_FINISH = {"stop": "end_turn", "tool_calls": "tool_use", "function_call": "tool_use", "length": "max_tokens",
           "content_filter": "refusal"}


class OpenAIProvider:
    is_remote = True

    def __init__(self, model: str, system: str, *, name: str = "openai", base_url: str | None = None) -> None:
        self.name = name
        self.model = model
        self.system = system
        self.base_url = base_url
        self.messages: list[dict] = [{"role": "system", "content": system}]
        self._client = None

    def checkpoint(self) -> int:
        return len(self.messages)

    def rollback(self, mark: int) -> None:
        del self.messages[mark:]

    def reset(self) -> None:
        self.messages = [{"role": "system", "content": self.system}]

    def probe(self) -> tuple[bool, str]:
        ok = bool(get_credential(self.name))
        return ok, "key ready" if ok else "no key"

    def _get_client(self):
        if self._client is None:
            import openai

            key = get_credential(self.name)
            if not key:
                raise ProviderError(f"No {self.name} key found. Run `orca init`, or export {env_var_hint(self.name)}.")
            kwargs = {"api_key": key}
            if self.base_url:
                kwargs["base_url"] = self.base_url
            self._client = openai.OpenAI(**kwargs)
        return self._client

    def add_user(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})

    def add_tool_results(self, results: list[ToolResultMsg]) -> None:
        for r in results:
            self.messages.append(
                {"role": "tool", "tool_call_id": r.call_id, "content": f"Error: {r.text}" if r.is_error else r.text}
            )

    def run_turn(self, on_text: TextSink, on_status: StatusSink) -> Turn:
        import openai

        text_parts: list[str] = []
        calls: dict[int, dict] = {}
        finish = "stop"
        try:
            stream = self._get_client().chat.completions.create(
                model=self.model,
                messages=self.messages,
                tools=[tool_schema_openai(s) for s in TOOL_SPECS],
                stream=True,
            )
            for chunk in stream:
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                delta = choice.delta
                if delta.content:
                    text_parts.append(delta.content)
                    on_text(delta.content)
                for tc in delta.tool_calls or []:
                    slot = calls.setdefault(tc.index, {"id": "", "name": "", "args": ""})
                    if tc.id:
                        slot["id"] = tc.id
                    if tc.function and tc.function.name:
                        slot["name"] = tc.function.name
                        on_status(f"preparing {tc.function.name}")
                    if tc.function and tc.function.arguments:
                        slot["args"] += tc.function.arguments
                if choice.finish_reason:
                    finish = choice.finish_reason
        except ProviderError:
            raise
        except openai.AuthenticationError as exc:
            raise ProviderError(f"{self.name} rejected the API key. Run `orca init` to set a new one.") from exc
        except openai.NotFoundError as exc:
            raise ProviderError(f"Model '{self.model}' wasn't found. Pick another with /model.") from exc
        except openai.RateLimitError as exc:
            raise ProviderError(f"Rate limited by {self.name}. Wait a moment and try again.", retryable=True) from exc
        except openai.APIConnectionError as exc:
            raise ProviderError(f"Couldn't reach {self.name}. Check your connection.", retryable=True) from exc
        except openai.APIStatusError as exc:
            raise ProviderError(f"{self.name} error ({exc.status_code}): {exc.message}") from exc

        text = "".join(text_parts)
        tool_calls: list[ToolCall] = []
        wire_calls = []
        for slot in calls.values():
            try:
                args = json.loads(slot["args"]) if slot["args"] else {}
            except json.JSONDecodeError:
                args = {}
            tool_calls.append(ToolCall(id=slot["id"], name=slot["name"], input=args))
            wire_calls.append(
                {"id": slot["id"], "type": "function", "function": {"name": slot["name"], "arguments": slot["args"] or "{}"}}
            )
        msg: dict = {"role": "assistant", "content": text or None}
        if wire_calls:
            msg["tool_calls"] = wire_calls
        self.messages.append(msg)
        stop = "tool_use" if tool_calls and finish != "length" else _FINISH.get(finish, "end_turn")
        return Turn(text=text, tool_calls=tool_calls, stop_reason=stop,
                    notice="The model declined this request." if stop == "refusal" else "")
