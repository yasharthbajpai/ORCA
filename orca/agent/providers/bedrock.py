"""Amazon Bedrock adapter: boto3 `converse_stream` with native tool use.

Converse gives one request shape across every model on Bedrock, so whichever
model the user picks in `/model` just works. Two auth modes: a Bedrock API
key (`AWS_BEARER_TOKEN_BEDROCK`, set in-process by `apply_bedrock_env`) or a
standard AWS profile (SigV4).

The configured model id is passed verbatim — cross-region inference profiles
carry a geo prefix (`us.`, `eu.`, `apac.`) and this adapter never rewrites it.
"""

from __future__ import annotations

import json
import os

from orca.agent.providers.base import ProviderError, StatusSink, TextSink, ToolCall, ToolResultMsg, Turn
from orca.agent.tools import TOOL_SPECS
from orca.config import OrcaConfig, apply_bedrock_env, get_credential

_ERROR_HINTS = {
    "AccessDeniedException": (
        "Access denied. The model probably isn't enabled for your account in this region — "
        "run `orca models advisors --bedrock` to see what you can use, or enable it in the "
        "Bedrock console under Model access."
    ),
    "ThrottlingException": "Bedrock is throttling requests. Wait a moment and try again.",
    "ValidationException": (
        "Bedrock rejected the request. Check the model id (cross-region profiles need a prefix "
        "like `us.anthropic.claude-sonnet-5-5`) with /model."
    ),
    "ModelNotReadyException": "The model is warming up on Bedrock's side. Try again shortly.",
    "ResourceNotFoundException": "Bedrock couldn't find that model id in this region. Pick another with /model.",
}
_RETRYABLE = {"ThrottlingException", "ModelNotReadyException", "ServiceUnavailableException"}
_STOP = {"end_turn": "end_turn", "tool_use": "tool_use", "max_tokens": "max_tokens", "stop_sequence": "end_turn",
         "content_filtered": "refusal", "guardrail_intervened": "refusal"}


def translate_error(exc: Exception) -> ProviderError:
    response = getattr(exc, "response", None)
    code = response.get("Error", {}).get("Code") if isinstance(response, dict) else None
    code = code or exc.__class__.__name__
    return ProviderError(f"Bedrock error ({code}): {_ERROR_HINTS.get(code) or str(exc)}", retryable=code in _RETRYABLE)


def _client(service: str, region: str, auth: str, profile: str):
    import boto3

    if auth == "api_key":
        return boto3.client(service, region_name=region)
    return boto3.Session(profile_name=profile).client(service, region_name=region)


class BedrockProvider:
    name = "bedrock"
    is_remote = True

    def __init__(self, config: OrcaConfig, system: str) -> None:
        self.model = config.model
        self.system = system
        self.region = config.bedrock.region
        self.auth = config.bedrock.auth
        self.profile = config.bedrock.profile
        self._config = config
        self.messages: list[dict] = []
        self._rt = None

    def checkpoint(self) -> int:
        return len(self.messages)

    def rollback(self, mark: int) -> None:
        del self.messages[mark:]

    def reset(self) -> None:
        self.messages = []

    def probe(self) -> tuple[bool, str]:
        if self.auth == "api_key":
            ok = bool(os.environ.get("AWS_BEARER_TOKEN_BEDROCK") or get_credential("bedrock"))
            return ok, "key ready" if ok else "no key"
        try:
            import boto3

            boto3.Session(profile_name=self.profile)
            return True, f"profile {self.profile}"
        except Exception:
            return False, "no profile"

    def _get_client(self):
        if self._rt is None:
            apply_bedrock_env(self._config)
            if self.auth == "api_key" and not os.environ.get("AWS_BEARER_TOKEN_BEDROCK"):
                raise ProviderError("No Bedrock API key found. Run `orca init`, or export AWS_BEARER_TOKEN_BEDROCK.")
            self._rt = _client("bedrock-runtime", self.region, self.auth, self.profile)
        return self._rt

    def add_user(self, text: str) -> None:
        # Converse needs strictly alternating roles, so fold into a trailing user turn.
        if self.messages and self.messages[-1]["role"] == "user":
            self.messages[-1]["content"].append({"text": text})
        else:
            self.messages.append({"role": "user", "content": [{"text": text}]})

    def add_tool_results(self, results: list[ToolResultMsg]) -> None:
        self.messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "toolResult": {
                            "toolUseId": r.call_id,
                            "content": [{"text": r.text}],
                            "status": "error" if r.is_error else "success",
                        }
                    }
                    for r in results
                ],
            }
        )

    def run_turn(self, on_text: TextSink, on_status: StatusSink) -> Turn:
        tool_config = {
            "tools": [
                {"toolSpec": {"name": s["name"], "description": s["description"], "inputSchema": {"json": s["input_schema"]}}}
                for s in TOOL_SPECS
            ]
        }
        text_parts: list[str] = []
        blocks: dict[int, dict] = {}
        stop = "end_turn"
        try:
            response = self._get_client().converse_stream(
                modelId=self.model,
                system=[{"text": self.system}],
                messages=self.messages,
                toolConfig=tool_config,
                inferenceConfig={"maxTokens": 16000},
            )
            for event in response["stream"]:
                if "contentBlockStart" in event:
                    start = event["contentBlockStart"]
                    tool = start.get("start", {}).get("toolUse")
                    if tool:
                        blocks[start["contentBlockIndex"]] = {"id": tool["toolUseId"], "name": tool["name"], "args": ""}
                        on_status(f"preparing {tool['name']}")
                elif "contentBlockDelta" in event:
                    d = event["contentBlockDelta"]
                    delta = d.get("delta", {})
                    if "text" in delta:
                        text_parts.append(delta["text"])
                        on_text(delta["text"])
                    elif "toolUse" in delta and d["contentBlockIndex"] in blocks:
                        blocks[d["contentBlockIndex"]]["args"] += delta["toolUse"].get("input", "")
                elif "messageStop" in event:
                    stop = _STOP.get(event["messageStop"].get("stopReason", "end_turn"), "end_turn")
        except ProviderError:
            raise
        except Exception as exc:  # botocore ClientError and friends
            raise translate_error(exc) from exc

        calls = []
        content: list[dict] = []
        text = "".join(text_parts)
        if text:
            content.append({"text": text})
        for b in blocks.values():
            try:
                args = json.loads(b["args"]) if b["args"] else {}
            except json.JSONDecodeError:
                args = {}
            calls.append(ToolCall(id=b["id"], name=b["name"], input=args))
            content.append({"toolUse": {"toolUseId": b["id"], "name": b["name"], "input": args}})
        self.messages.append({"role": "assistant", "content": content or [{"text": ""}]})
        notice = "The model declined this request." if stop == "refusal" else ""
        return Turn(text=text, tool_calls=calls, stop_reason="tool_use" if calls and stop != "max_tokens" else stop, notice=notice)


def list_accessible_models(*, region: str, auth: str = "api_key", profile: str = "default") -> list[dict]:
    """`bedrock:ListFoundationModels` — turns the most common Bedrock failure
    (AccessDenied on a model you never enabled) into a readable list."""
    try:
        resp = _client("bedrock", region, auth, profile).list_foundation_models()
    except Exception as exc:
        raise translate_error(exc) from exc
    return [
        {"modelId": m.get("modelId"), "modelName": m.get("modelName"), "providerName": m.get("providerName")}
        for m in resp.get("modelSummaries", [])
    ]
