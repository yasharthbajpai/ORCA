"""Orca configuration: ~/.orca/config.toml plus credential resolution.

Config holds model and policy *choices*. It never holds a secret — every
credential resolves environment-variable-first, then macOS Keychain via
`keyring`, and is never written to the TOML file.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore

import tomli_w

ORCA_HOME = Path.home() / ".orca"
CONFIG_PATH = ORCA_HOME / "config.toml"
HISTORY_PATH = ORCA_HOME / "history"
AUDIT_LOG_PATH = ORCA_HOME / "audit.jsonl"

CLOUD_PROVIDERS = ("openai", "anthropic", "openrouter", "bedrock")
ESCALATION_POLICIES = ("ask", "auto", "never")

# service name used for every Orca secret stored in the macOS Keychain
KEYRING_SERVICE = "orca-cli"

_ENV_VAR_BY_PROVIDER = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "bedrock": "AWS_BEARER_TOKEN_BEDROCK",
}


@dataclass
class BedrockConfig:
    region: str = "us-east-1"
    auth: str = "api_key"  # "api_key" -> AWS_BEARER_TOKEN_BEDROCK, or "sigv4"
    profile: str = "default"


@dataclass
class AdvisorConfig:
    provider: str = "anthropic"
    model: str = "claude-sonnet-4-6"
    bedrock: BedrockConfig = field(default_factory=BedrockConfig)


@dataclass
class LocalConfig:
    model: str = "mlx-community/Qwen3-8B-4bit"


@dataclass
class PolicyConfig:
    escalation: str = "ask"  # ask | auto | never


@dataclass
class UiConfig:
    theme: str = "abyss"
    banner: bool = True


@dataclass
class OrcaConfig:
    local: LocalConfig = field(default_factory=LocalConfig)
    advisor: AdvisorConfig = field(default_factory=AdvisorConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    ui: UiConfig = field(default_factory=UiConfig)

    @classmethod
    def load(cls, path: Path = CONFIG_PATH) -> "OrcaConfig":
        if not path.exists():
            return cls()
        with open(path, "rb") as f:
            raw = tomllib.load(f)
        return cls._from_dict(raw)

    @classmethod
    def _from_dict(cls, raw: dict[str, Any]) -> "OrcaConfig":
        local = LocalConfig(**raw.get("local", {}))
        advisor_raw = dict(raw.get("advisor", {}))
        bedrock_raw = advisor_raw.pop("bedrock", {})
        advisor = AdvisorConfig(
            provider=advisor_raw.get("provider", "anthropic"),
            model=advisor_raw.get("model", "claude-sonnet-4-6"),
            bedrock=BedrockConfig(**bedrock_raw),
        )
        policy = PolicyConfig(**raw.get("policy", {}))
        ui = UiConfig(**raw.get("ui", {}))
        return cls(local=local, advisor=advisor, policy=policy, ui=ui)

    def to_dict(self) -> dict[str, Any]:
        return {
            "local": {"model": self.local.model},
            "advisor": {
                "provider": self.advisor.provider,
                "model": self.advisor.model,
                "bedrock": {
                    "region": self.advisor.bedrock.region,
                    "auth": self.advisor.bedrock.auth,
                    "profile": self.advisor.bedrock.profile,
                },
            },
            "policy": {"escalation": self.policy.escalation},
            "ui": {"theme": self.ui.theme, "banner": self.ui.banner},
        }

    def save(self, path: Path = CONFIG_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            tomli_w.dump(self.to_dict(), f)


def ensure_orca_home() -> None:
    ORCA_HOME.mkdir(parents=True, exist_ok=True)


# --- Credential resolution ----------------------------------------------


def get_credential(provider: str) -> str | None:
    """Resolve a provider credential: environment variable first, then the
    macOS Keychain. Never read from, or written to, config.toml."""
    env_var = _ENV_VAR_BY_PROVIDER.get(provider)
    if env_var:
        value = os.environ.get(env_var)
        if value:
            return value

    try:
        import keyring

        value = keyring.get_password(KEYRING_SERVICE, provider)
        if value:
            return value
    except Exception:
        pass

    return None


def set_credential(provider: str, value: str) -> None:
    """Store a credential in the macOS Keychain. Config.toml is never
    touched by this call."""
    import keyring

    keyring.set_password(KEYRING_SERVICE, provider, value)


def has_credential(provider: str) -> bool:
    return get_credential(provider) is not None


def apply_bedrock_env(config: OrcaConfig) -> None:
    """If Bedrock is configured for bearer-token auth and the key lives in
    Keychain, set AWS_BEARER_TOKEN_BEDROCK in this process's environment.

    boto3 only reads that token from the environment (it can't be passed
    as an explicit client/session parameter — see boto3#4723), so this is
    the one deliberate exception to "never touch process env from a
    secret store silently": it's required for the SDK to work at all, and
    it's scoped to this process only.
    """
    if config.advisor.provider != "bedrock" or config.advisor.bedrock.auth != "api_key":
        return
    if os.environ.get("AWS_BEARER_TOKEN_BEDROCK"):
        return
    token = get_credential("bedrock")
    if token:
        os.environ["AWS_BEARER_TOKEN_BEDROCK"] = token
