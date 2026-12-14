"""OpenRouter advisor backend: OpenAI-compatible /v1/chat/completions."""

from __future__ import annotations

import json
from typing import Iterator

import httpx

from orca.config import get_credential
from orca.models.cloud.base import Advisor, AdvisorError, Msg

_API_URL = "https://openrouter.ai/api/v1/chat/completions"


class OpenRouterAdvisor(Advisor):
    name = "openrouter"

    def __init__(self, model_id: str = "anthropic/claude-sonnet-4.6"):
        self.model_id = model_id

    def probe(self) -> tuple[bool, str]:
        if get_credential("openrouter"):
            return True, "openrouter"
        return False, "no key"

    def stream(self, system: str, messages: list[Msg], max_tokens: int) -> Iterator[str]:
        api_key = get_credential("openrouter")
        if not api_key:
            raise AdvisorError("No OPENROUTER_API_KEY found (env or Keychain).")

        payload = {
            "model": self.model_id,
            "max_tokens": max_tokens,
            "stream": True,
            "messages": [{"role": "system", "content": system}]
            + [{"role": m.role, "content": m.content} for m in messages],
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/orca-cli",
            "X-Title": "Orca",
        }

        try:
            with httpx.stream("POST", _API_URL, headers=headers, json=payload, timeout=60.0) as resp:
                if resp.status_code >= 400:
                    body = resp.read().decode(errors="replace")
                    raise AdvisorError(
                        f"OpenRouter request failed ({resp.status_code}): {body[:300]}",
                        retryable=resp.status_code in (429, 500, 502, 503),
                    )
                for line in resp.iter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    data = line[len("data: ") :]
                    if data == "[DONE]":
                        break
                    chunk = json.loads(data)
                    delta = chunk.get("choices", [{}])[0].get("delta", {})
                    text = delta.get("content")
                    if text:
                        yield text
        except httpx.HTTPError as exc:
            raise AdvisorError(f"OpenRouter connection error: {exc}", retryable=True) from exc
