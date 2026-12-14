"""Anthropic advisor backend: /v1/messages over httpx, SSE streaming."""

from __future__ import annotations

import json
from typing import Iterator

import httpx

from orca.config import get_credential
from orca.models.cloud.base import Advisor, AdvisorError, Msg

_API_URL = "https://api.anthropic.com/v1/messages"
_ANTHROPIC_VERSION = "2023-06-01"


class AnthropicAdvisor(Advisor):
    name = "anthropic"

    def __init__(self, model_id: str = "claude-sonnet-4-6"):
        self.model_id = model_id

    def probe(self) -> tuple[bool, str]:
        if get_credential("anthropic"):
            return True, "anthropic"
        return False, "no key"

    def stream(self, system: str, messages: list[Msg], max_tokens: int) -> Iterator[str]:
        api_key = get_credential("anthropic")
        if not api_key:
            raise AdvisorError("No ANTHROPIC_API_KEY found (env or Keychain).")

        payload = {
            "model": self.model_id,
            "max_tokens": max_tokens,
            "system": system,
            "stream": True,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
        }
        headers = {
            "x-api-key": api_key,
            "anthropic-version": _ANTHROPIC_VERSION,
            "Content-Type": "application/json",
        }

        try:
            with httpx.stream("POST", _API_URL, headers=headers, json=payload, timeout=60.0) as resp:
                if resp.status_code >= 400:
                    body = resp.read().decode(errors="replace")
                    raise AdvisorError(
                        f"Anthropic request failed ({resp.status_code}): {body[:300]}",
                        retryable=resp.status_code in (429, 500, 502, 503, 529),
                    )
                for line in resp.iter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    event = json.loads(line[len("data: ") :])
                    if event.get("type") == "content_block_delta":
                        text = event.get("delta", {}).get("text")
                        if text:
                            yield text
        except httpx.HTTPError as exc:
            raise AdvisorError(f"Anthropic connection error: {exc}", retryable=True) from exc
