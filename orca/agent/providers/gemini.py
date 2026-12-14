"""Google Gemini adapter: the `google-genai` SDK with automatic function
calling switched off, so Orca itself runs (and asks permission for) tools.

The model's own `Content` is stored untouched, which keeps thought
signatures intact across turns."""

from __future__ import annotations

from orca.agent.providers.base import ProviderError, StatusSink, TextSink, ToolCall, ToolResultMsg, Turn
from orca.agent.tools import TOOL_SPECS
from orca.config import env_var_hint, get_credential


class GeminiProvider:
    name = "gemini"
    is_remote = True

    def __init__(self, model: str, system: str) -> None:
        self.model = model
        self.system = system
        self.contents: list = []
        self._client = None
        self._n = 0

    def checkpoint(self) -> int:
        return len(self.contents)

    def rollback(self, mark: int) -> None:
        del self.contents[mark:]

    def reset(self) -> None:
        self.contents = []

    def probe(self) -> tuple[bool, str]:
        ok = bool(get_credential("gemini"))
        return ok, "key ready" if ok else "no key"

    def _get_client(self):
        if self._client is None:
            from google import genai

            key = get_credential("gemini")
            if not key:
                raise ProviderError(f"No Gemini key found. Run `orca init`, or export {env_var_hint('gemini')}.")
            self._client = genai.Client(api_key=key)
        return self._client

    def _types(self):
        from google.genai import types

        return types

    def add_user(self, text: str) -> None:
        t = self._types()
        self.contents.append(t.Content(role="user", parts=[t.Part(text=text)]))

    def add_tool_results(self, results: list[ToolResultMsg]) -> None:
        t = self._types()
        parts = [
            t.Part.from_function_response(
                name=r.name, response={"error": r.text} if r.is_error else {"output": r.text}
            )
            for r in results
        ]
        self.contents.append(t.Content(role="user", parts=parts))

    def run_turn(self, on_text: TextSink, on_status: StatusSink) -> Turn:
        from google.genai import errors

        t = self._types()
        config = t.GenerateContentConfig(
            system_instruction=self.system,
            tools=[
                t.Tool(
                    function_declarations=[
                        t.FunctionDeclaration(
                            name=s["name"], description=s["description"], parameters_json_schema=s["input_schema"]
                        )
                        for s in TOOL_SPECS
                    ]
                )
            ],
            automatic_function_calling=t.AutomaticFunctionCallingConfig(disable=True),
        )
        parts: list = []
        finish = ""
        try:
            for chunk in self._get_client().models.generate_content_stream(
                model=self.model, contents=self.contents, config=config
            ):
                if not chunk.candidates:
                    continue
                cand = chunk.candidates[0]
                if cand.finish_reason:
                    finish = str(getattr(cand.finish_reason, "name", cand.finish_reason))
                for part in (cand.content.parts if cand.content and cand.content.parts else []):
                    parts.append(part)
                    if part.function_call:
                        on_status(f"preparing {part.function_call.name}")
                    elif part.text and not part.thought:
                        on_text(part.text)
        except ProviderError:
            raise
        except errors.ClientError as exc:
            code = getattr(exc, "code", "")
            if code in (401, 403):
                raise ProviderError("Gemini rejected the API key. Run `orca init` to set a new one.") from exc
            if code == 404:
                raise ProviderError(f"Model '{self.model}' wasn't found. Pick another with /model.") from exc
            if code == 429:
                raise ProviderError("Rate limited by Gemini. Wait a moment and try again.", retryable=True) from exc
            raise ProviderError(f"Gemini error ({code}): {getattr(exc, 'message', exc)}") from exc
        except errors.ServerError as exc:
            raise ProviderError(f"Gemini is having trouble ({getattr(exc, 'code', '')}). Try again shortly.", retryable=True) from exc

        calls: list[ToolCall] = []
        for part in parts:
            if part.function_call:
                self._n += 1
                fc = part.function_call
                calls.append(ToolCall(id=fc.id or f"call_{self._n}", name=fc.name, input=dict(fc.args or {})))
        text = "".join(p.text for p in parts if p.text and not p.thought)
        self.contents.append(t.Content(role="model", parts=parts or [t.Part(text="")]))

        if calls:
            stop = "tool_use"
        elif finish == "MAX_TOKENS":
            stop = "max_tokens"
        elif finish in ("SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "RECITATION"):
            stop = "refusal"
        else:
            stop = "end_turn"
        return Turn(text=text, tool_calls=calls, stop_reason=stop,
                    notice="The model declined this request." if stop == "refusal" else "")
