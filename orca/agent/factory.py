"""Builds the configured provider adapter. The one place that knows which
class sits behind `config.provider`."""

from __future__ import annotations

from orca.agent.providers.base import Provider
from orca.config import OrcaConfig

OPENROUTER_URL = "https://openrouter.ai/api/v1"


def build_provider(config: OrcaConfig, system: str) -> Provider:
    name = config.provider
    if name == "anthropic":
        from orca.agent.providers.anthropic import AnthropicProvider

        return AnthropicProvider(config.model, system)
    if name == "bedrock":
        from orca.agent.providers.bedrock import BedrockProvider

        return BedrockProvider(config, system)
    if name == "openai":
        from orca.agent.providers.openai import OpenAIProvider

        return OpenAIProvider(config.model, system)
    if name == "openrouter":
        from orca.agent.providers.openai import OpenAIProvider

        return OpenAIProvider(config.model, system, name="openrouter", base_url=OPENROUTER_URL)
    if name == "gemini":
        from orca.agent.providers.gemini import GeminiProvider

        return GeminiProvider(config.model, system)
    if name == "local":
        from orca.agent.providers.local import LocalProvider

        return LocalProvider(config.model, system)
    raise ValueError(f"Unknown provider: {name!r}")
