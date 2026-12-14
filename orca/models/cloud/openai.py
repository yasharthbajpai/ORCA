"""OpenAI advisor backend: /v1/chat/completions over httpx, SSE streaming."""

from __future__ import annotations

import json
from typing import Iterator

import httpx

from orca.config import get_credential
from orca.models.cloud.base import Advisor, AdvisorError, Msg

_API_URL = "https://api.openai.com/v1/chat/completions"


class OpenAIAdvisor(Advisor):
    name = "openai"

    def __init__(self, model_id: str = "gpt-5.1"):
        self.model_id = model_id

    def probe(self) -> tuple[bool, str]:
        if get_credential("openai"):
            return True, "openai"
        return False, "no key"

    def stream(self, system: str, messages: list[Msg], max_tokens: int) -> Iterator[str]:
        api_key = get_credential("openai")
        if not api_key:
            raise AdvisorError("No OPENAI_API_KEY found (env or Keychain).")

        payload = {
            "model": self.model_id,
            "max_tokens": max_tokens,
            "stream": True,
            "messages": [{"role": "system", "content": system}]
            + [{"role": m.role, "content": m.content} for m in messages],
        }
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

        try:
            with httpx.stream("POST", _API_URL, headers=headers, json=payload, timeout=60.0) as resp:
                if resp.status_code >= 400:
                    body = resp.read().decode(errors="replace")
                    raise AdvisorError(
                        f"OpenAI request failed ({resp.status_code}): {body[:300]}",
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
            raise AdvisorError(f"OpenAI connection error: {exc}", retryable=True) from exc
