"""Orca configuration: ~/.orca/config.toml plus credential resolution.

Config holds provider and model *choices*. It never holds a secret — every
credential resolves environment-variable-first, then the system keychain via
`keyring`, and is never written to the TOML file.

Each provider remembers its own model, so switching provider and back
doesn't lose your pick:

    provider = "anthropic"

    [providers.anthropic]
    model = "claude-sonnet-5-5"

    [providers.bedrock]
    model = "us.anthropic.claude-sonnet-5-5"
    region = "us-east-1"
"""

from __future__ import annotations

import os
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

# Providers that drive Orca. `local` is the offline MLX model (Apple Silicon).
PROVIDERS = ("anthropic", "bedrock", "openai", "gemini", "openrouter", "local")
REMOTE_PROVIDERS = tuple(p for p in PROVIDERS if p != "local")
PERMISSION_MODES = ("ask", "auto")

# What each provider uses until the user picks something else.
DEFAULT_MODELS: dict[str, str] = {
    "anthropic": "claude-sonnet-5-5",
    "bedrock": "us.anthropic.claude-sonnet-5-5",
    "openai": "gpt-6-luna",
    "gemini": "gemini-4-hydrogen",
    "openrouter": "anthropic/claude-sonnet-5.5",
    "local": "mlx-community/Qwen3-8B-4bit",
}

# Shown as quick picks by `orca init` and `/model`; any model id can be typed instead.
SUGGESTED_MODELS: dict[str, tuple[str, ...]] = {
    "anthropic": ("claude-sonnet-5-5", "claude-opus-5-5", "claude-haiku-5-5"),
    "bedrock": ("us.anthropic.claude-sonnet-5-5", "us.anthropic.claude-opus-5-5", "us.anthropic.claude-haiku-5-5"),
    "openai": ("gpt-6-luna", "gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.3-astra"),
    "gemini": ("gemini-4-hydrogen", "gemini-4-neon", "gemini-4-carbon", "gemini-3.8-flash"),
    "openrouter": ("anthropic/claude-sonnet-5.5", "anthropic/claude-opus-5.5", "openai/gpt-6.2-sol"),
    "local": ("mlx-community/Qwen3-8B-4bit", "shuhulx/Qwopus3.5-4B-Coder-Fable5-v1-MLX-4bit", "AtomicChat/ornith-9b-MLX-4bit"),
}

PROVIDER_LABELS = {
    "anthropic": "Anthropic (Claude)",
    "bedrock": "Amazon Bedrock",
    "openai": "OpenAI",
    "gemini": "Google Gemini",
    "openrouter": "OpenRouter",
    "local": "Local, offline (Apple Silicon)",
}

# service name used for every Orca secret stored in the system keychain
KEYRING_SERVICE = "orca-cli"

_ENV_VARS_BY_PROVIDER: dict[str, tuple[str, ...]] = {
    "openai": ("OPENAI_API_KEY",),
    # The Anthropic SDK also resolves ANTHROPIC_AUTH_TOKEN and `ant auth login`
    # on its own, so those aren't treated as an API key here.
    "anthropic": ("ANTHROPIC_API_KEY",),
    "openrouter": ("OPENROUTER_API_KEY",),
    "bedrock": ("AWS_BEARER_TOKEN_BEDROCK",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
}


@dataclass
class BedrockConfig:
    region: str = "us-east-1"
    auth: str = "api_key"  # "api_key" -> AWS_BEARER_TOKEN_BEDROCK, or "sigv4"
    profile: str = "default"


@dataclass
class PrivacyConfig:
    # Extra gitignore-style patterns that must never leave the machine,
    # on top of the built-in secret-file patterns and a project's .orcaignore.
    local_only: list[str] = field(default_factory=list)


@dataclass
class PolicyConfig:
    permissions: str = "ask"  # ask | auto  (auto == --yolo for every session)


@dataclass
class UiConfig:
    theme: str = "abyss"
    banner: bool = True


def _known(cls, raw: dict[str, Any]) -> dict[str, Any]:
    """Keep only keys a dataclass knows, so old or hand-edited configs load."""
    return {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}


@dataclass
class OrcaConfig:
    provider: str = "anthropic"
    models: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_MODELS))
    bedrock: BedrockConfig = field(default_factory=BedrockConfig)
    privacy: PrivacyConfig = field(default_factory=PrivacyConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    ui: UiConfig = field(default_factory=UiConfig)

    # --- the active selection -------------------------------------------

    @property
    def model(self) -> str:
        return self.models.get(self.provider) or DEFAULT_MODELS[self.provider]

    def set_model(self, model: str, provider: str | None = None) -> None:
        self.models[provider or self.provider] = model

    @property
    def is_remote(self) -> bool:
        return self.provider != "local"

    # --- load / save -----------------------------------------------------

    @classmethod
    def load(cls, path: Path | None = None) -> "OrcaConfig":
        path = path or CONFIG_PATH
        if not path.exists():
            return cls()
        with open(path, "rb") as f:
            raw = tomllib.load(f)
        return cls._from_dict(raw)

    @classmethod
    def _from_dict(cls, raw: dict[str, Any]) -> "OrcaConfig":
        config = cls()
        models = dict(DEFAULT_MODELS)
        bedrock_raw: dict[str, Any] = {}

        # Orca 0.1 format: [local] + [advisor]. Carry the choices over.
        legacy_advisor = raw.get("advisor")
        if legacy_advisor and "provider" not in raw:
            provider = legacy_advisor.get("provider", "anthropic")
            if provider in PROVIDERS:
                config.provider = provider
                if legacy_advisor.get("model"):
                    models[provider] = legacy_advisor["model"]
            bedrock_raw = dict(legacy_advisor.get("bedrock", {}))
        legacy_local = raw.get("local", {}).get("model")
        if legacy_local:
            models["local"] = legacy_local

        provider = raw.get("provider")
        if provider in PROVIDERS:
            config.provider = provider

        for name, section in raw.get("providers", {}).items():
            if name not in PROVIDERS or not isinstance(section, dict):
                continue
            if section.get("model"):
                models[name] = section["model"]
            if name == "bedrock":
                bedrock_raw = {**bedrock_raw, **section}

        config.models = models
        config.bedrock = BedrockConfig(**_known(BedrockConfig, bedrock_raw))
        config.privacy = PrivacyConfig(**_known(PrivacyConfig, raw.get("privacy", {})))
        config.policy = PolicyConfig(**_known(PolicyConfig, raw.get("policy", {})))
        config.ui = UiConfig(**_known(UiConfig, raw.get("ui", {})))
        if config.policy.permissions not in PERMISSION_MODES:
            config.policy.permissions = "ask"
        return config

    def to_dict(self) -> dict[str, Any]:
        providers: dict[str, dict[str, Any]] = {name: {"model": model} for name, model in self.models.items()}
        providers["bedrock"].update(
            {
                "region": self.bedrock.region,
                "auth": self.bedrock.auth,
                "profile": self.bedrock.profile,
            }
        )
        return {
            "provider": self.provider,
            "providers": providers,
            "privacy": {"local_only": list(self.privacy.local_only)},
            "policy": {"permissions": self.policy.permissions},
            "ui": {"theme": self.ui.theme, "banner": self.ui.banner},
        }

    def save(self, path: Path | None = None) -> None:
        path = path or CONFIG_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            tomli_w.dump(self.to_dict(), f)


def is_apple_silicon() -> bool:
    """The local MLX model only runs on Apple Silicon Macs."""
    import platform
    import sys

    return sys.platform == "darwin" and platform.machine() == "arm64"


def available_providers() -> tuple[str, ...]:
    return PROVIDERS if is_apple_silicon() else tuple(p for p in PROVIDERS if p != "local")


def ensure_orca_home() -> None:
    ORCA_HOME.mkdir(parents=True, exist_ok=True)


# --- Credential resolution ----------------------------------------------


class CredentialStoreError(Exception):
    """The system keychain isn't usable (common on headless Linux)."""


def env_var_hint(provider: str) -> str:
    names = _ENV_VARS_BY_PROVIDER.get(provider)
    return names[0] if names else f"{provider.upper()}_API_KEY"


def get_credential(provider: str) -> str | None:
    """Resolve a provider credential: environment variable first, then the
    system keychain. Never read from, or written to, config.toml."""
    for env_var in _ENV_VARS_BY_PROVIDER.get(provider, ()):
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
    """Store a credential in the system keychain. Config.toml is never
    touched by this call."""
    try:
        import keyring

        keyring.set_password(KEYRING_SERVICE, provider, value)
    except Exception as exc:
        raise CredentialStoreError(
            f"Couldn't use the system keychain ({exc.__class__.__name__}). "
            f"Set the key in your shell instead: export {env_var_hint(provider)}=..."
        ) from exc


def has_credential(provider: str) -> bool:
    return get_credential(provider) is not None


def apply_bedrock_env(config: OrcaConfig) -> None:
    """If Bedrock is configured for bearer-token auth and the key lives in
    the keychain, set AWS_BEARER_TOKEN_BEDROCK in this process's environment.

    boto3 only reads that token from the environment (it can't be passed
    as an explicit client/session parameter — see boto3#4723), so this is
    the one deliberate exception to "never touch process env from a
    secret store silently": it's required for the SDK to work at all, and
    it's scoped to this process only.
    """
    if config.provider != "bedrock" or config.bedrock.auth != "api_key":
        return
    if os.environ.get("AWS_BEARER_TOKEN_BEDROCK"):
        return
    token = get_credential("bedrock")
    if token:
        os.environ["AWS_BEARER_TOKEN_BEDROCK"] = token
