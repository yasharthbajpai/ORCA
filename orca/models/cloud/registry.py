"""Builds the configured Advisor instance from OrcaConfig.

This is the one place that knows how to turn `[advisor]` config into a
concrete backend — everything downstream (orchestrator, UI, audit log)
only ever touches the `Advisor` protocol.
"""

from __future__ import annotations

from orca.config import OrcaConfig
from orca.models.cloud.base import Advisor


def build_advisor(config: OrcaConfig) -> Advisor:
    provider = config.advisor.provider

    if provider == "openai":
        from orca.models.cloud.openai import OpenAIAdvisor

        return OpenAIAdvisor(config.advisor.model)
    if provider == "anthropic":
        from orca.models.cloud.anthropic import AnthropicAdvisor

        return AnthropicAdvisor(config.advisor.model)
    if provider == "openrouter":
        from orca.models.cloud.openrouter import OpenRouterAdvisor

        return OpenRouterAdvisor(config.advisor.model)
    if provider == "bedrock":
        from orca.models.cloud.bedrock import BedrockAdvisor

        return BedrockAdvisor.from_config(config)

    raise ValueError(f"Unknown advisor provider: {provider!r}")


def probe_advisor_ready(config: OrcaConfig) -> tuple[bool, str]:
    """Cheap readiness check for the splash screen. Never makes a network
    call — credential presence only."""
    try:
        advisor = build_advisor(config)
        return advisor.probe()
    except Exception:
        return False, "unavailable"
