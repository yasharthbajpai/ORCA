from pathlib import Path

from orca.config import OrcaConfig, get_credential


def test_default_config_roundtrip(tmp_path):
    config = OrcaConfig()
    path = tmp_path / "config.toml"
    config.save(path)
    loaded = OrcaConfig.load(path)
    assert loaded.local.model == config.local.model
    assert loaded.advisor.provider == config.advisor.provider
    assert loaded.policy.escalation == config.policy.escalation


def test_load_missing_file_returns_defaults(tmp_path):
    config = OrcaConfig.load(tmp_path / "does_not_exist.toml")
    assert config.policy.escalation == "ask"


def test_credential_env_var_precedence(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-from-env")
    assert get_credential("openai") == "sk-test-from-env"


def test_credential_absent_returns_none(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("keyring.get_password", lambda service, key: None)
    assert get_credential("anthropic") is None


def test_config_never_serializes_secrets(tmp_path):
    # `auth = "api_key"` is a mode *label*, not a credential value — the
    # actual key never lives on OrcaConfig or in to_dict()'s output.
    config = OrcaConfig()
    d = config.to_dict()
    assert set(d.keys()) == {"local", "advisor", "policy", "ui"}
    assert set(d["advisor"].keys()) == {"provider", "model", "bedrock"}
    assert set(d["advisor"]["bedrock"].keys()) == {"region", "auth", "profile"}
    # No field holds an actual token/secret value.
    serialized = str(d)
    assert "sk-" not in serialized
    assert "AWS_BEARER_TOKEN_BEDROCK" not in serialized
