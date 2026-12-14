"""Amazon Bedrock advisor backend.

Uses the Converse API (`converse_stream`) rather than raw `invoke_model`:
Converse gives one message shape across every model on Bedrock, so this
file doesn't need a per-vendor request-body format the way raw invoke
would.

Two auth modes, matched to how a user is likely to actually have
credentials:

- `api_key`: a Bedrock API key via the `AWS_BEARER_TOKEN_BEDROCK` env var.
  boto3 only reads this from the environment — it cannot be passed as an
  explicit client/session parameter (see https://github.com/boto/boto3/issues/4723) —
  so `orca.config.apply_bedrock_env` sets it in-process before this backend
  constructs its client.
- `sigv4`: a standard named profile (`~/.aws/credentials`, SSO, etc.)

Region is required and is part of the model identity: cross-region
inference profiles carry a geo prefix (`us.`, `eu.`, `apac.`), and a bare
`anthropic.claude-...` id fails in regions that only expose the profile
form. This backend never rewrites a configured model id — what's in
config.toml is passed to `converse_stream` verbatim.
"""

from __future__ import annotations

from typing import Iterator

from orca.config import OrcaConfig, apply_bedrock_env
from orca.models.cloud.base import Advisor, AdvisorError, Msg

_RETRYABLE_ERROR_CODES = {"ThrottlingException", "ModelNotReadyException", "ServiceUnavailableException"}

_ERROR_HINTS = {
    "AccessDeniedException": (
        "Access denied. This usually means the model isn't enabled for your "
        "account in this region yet — run `orca models advisors --bedrock` "
        "to see which models you actually have access to, or enable it in "
        "the Bedrock console under Model access."
    ),
    "ThrottlingException": "Bedrock is throttling requests. Orca will retry with backoff.",
    "ValidationException": (
        "Bedrock rejected the request shape — check that the model id includes "
        "the correct region prefix (e.g. `us.anthropic.claude-sonnet-4-6`) for "
        "cross-region inference profiles."
    ),
    "ModelNotReadyException": "The model is warming up on Bedrock's side. Orca will retry shortly.",
}


class BedrockAdvisor(Advisor):
    name = "bedrock"

    def __init__(self, model_id: str, *, region: str, auth: str = "api_key", profile: str = "default"):
        self.model_id = model_id
        self.region = region
        self.auth = auth
        self.profile = profile
        self._client = None

    @classmethod
    def from_config(cls, config: OrcaConfig) -> "BedrockAdvisor":
        b = config.advisor.bedrock
        return cls(config.advisor.model, region=b.region, auth=b.auth, profile=b.profile)

    def _get_client(self):
        if self._client is not None:
            return self._client
        try:
            import boto3
        except ImportError as exc:
            raise AdvisorError(
                "Bedrock support isn't installed. Run: pip install 'orca[bedrock]'"
            ) from exc

        if self.auth == "api_key":
            import os

            if not os.environ.get("AWS_BEARER_TOKEN_BEDROCK"):
                raise AdvisorError(
                    "No Bedrock API key found. Set it via `orca init` or "
                    "export AWS_BEARER_TOKEN_BEDROCK."
                )
            self._client = boto3.client("bedrock-runtime", region_name=self.region)
        else:
            session = boto3.Session(profile_name=self.profile)
            self._client = session.client("bedrock-runtime", region_name=self.region)
        return self._client

    def probe(self) -> tuple[bool, str]:
        import os

        if self.auth == "api_key":
            from orca.config import get_credential

            has_key = bool(os.environ.get("AWS_BEARER_TOKEN_BEDROCK") or get_credential("bedrock"))
            return has_key, "bedrock" if has_key else "no key"

        # sigv4: presence of a profile is the cheap check; we don't call AWS here.
        try:
            import boto3

            boto3.Session(profile_name=self.profile)
            return True, f"bedrock ({self.profile})"
        except Exception:
            return False, "no profile"

    def stream(self, system: str, messages: list[Msg], max_tokens: int) -> Iterator[str]:
        client = self._get_client()

        converse_messages = [
            {"role": m.role, "content": [{"text": m.content}]} for m in messages
        ]

        try:
            response = client.converse_stream(
                modelId=self.model_id,
                system=[{"text": system}],
                messages=converse_messages,
                inferenceConfig={"maxTokens": max_tokens, "temperature": 0.2},
            )
            for event in response["stream"]:
                delta = event.get("contentBlockDelta", {}).get("delta", {})
                text = delta.get("text")
                if text:
                    yield text
        except Exception as exc:  # botocore.exceptions.ClientError, etc.
            raise _translate_error(exc) from exc


def _translate_error(exc: Exception) -> AdvisorError:
    response = getattr(exc, "response", None)
    code = None
    if isinstance(response, dict):
        code = response.get("Error", {}).get("Code")
    if code is None:
        code = exc.__class__.__name__

    hint = _ERROR_HINTS.get(code)
    retryable = code in _RETRYABLE_ERROR_CODES
    message = f"Bedrock error ({code}): {hint or str(exc)}"
    return AdvisorError(message, retryable=retryable)


def list_accessible_models(*, region: str, auth: str = "api_key", profile: str = "default") -> list[dict]:
    """`bedrock:ListFoundationModels` — used by `orca models advisors --bedrock`
    to turn the most common Bedrock failure (AccessDeniedException on a
    model you never enabled) into a readable list at setup time, instead of
    a botocore traceback mid-agent-loop."""
    import boto3

    if auth == "api_key":
        client = boto3.client("bedrock", region_name=region)
    else:
        session = boto3.Session(profile_name=profile)
        client = session.client("bedrock", region_name=region)

    try:
        resp = client.list_foundation_models()
    except Exception as exc:
        raise _translate_error(exc) from exc

    return [
        {
            "modelId": m.get("modelId"),
            "modelName": m.get("modelName"),
            "providerName": m.get("providerName"),
            "inputModalities": m.get("inputModalities", []),
        }
        for m in resp.get("modelSummaries", [])
    ]
