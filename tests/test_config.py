from orca.config import (
    DEFAULT_MODELS,
    OrcaConfig,
    get_credential,
    set_credential,
    CredentialStoreError,
)


def test_defaults_per_provider():
    c = OrcaConfig()
    assert c.provider == "anthropic" and c.model == "claude-sonnet-5-5"
    assert DEFAULT_MODELS["bedrock"] == "us.anthropic.claude-sonnet-5-5"
    assert DEFAULT_MODELS["openai"] == "gpt-6-luna"
    assert DEFAULT_MODELS["gemini"] == "gemini-4-hydrogen"


def test_roundtrip_keeps_each_providers_model(tmp_path):
    c = OrcaConfig()
    c.provider = "gemini"
    c.set_model("gemini-4-neon")
    c.set_model("gpt-6.2-sol", "openai")
    c.bedrock.region = "eu-west-1"
    path = tmp_path / "config.toml"
    c.save(path)
    loaded = OrcaConfig.load(path)
    assert loaded.provider == "gemini" and loaded.model == "gemini-4-neon"
    assert loaded.models["openai"] == "gpt-6.2-sol"
    assert loaded.models["anthropic"] == "claude-sonnet-5-5"
    assert loaded.bedrock.region == "eu-west-1"


def test_load_missing_file_returns_defaults(tmp_path):
    assert OrcaConfig.load(tmp_path / "nope.toml").provider == "anthropic"


def test_migrates_the_old_advisor_format(tmp_path):
    old = tmp_path / "config.toml"
    old.write_text(
        '[local]\nmodel = "mlx-community/Qwen3-8B-4bit"\n\n'
        '[advisor]\nprovider = "bedrock"\nmodel = "us.anthropic.claude-sonnet-4-6"\n\n'
        '[advisor.bedrock]\nregion = "us-west-2"\nauth = "sigv4"\nprofile = "work"\n\n'
        '[policy]\nescalation = "ask"\n\n[ui]\ntheme = "abyss"\nbanner = true\n'
    )
    c = OrcaConfig.load(old)
    assert c.provider == "bedrock" and c.model == "us.anthropic.claude-sonnet-4-6"
    assert (c.bedrock.region, c.bedrock.auth, c.bedrock.profile) == ("us-west-2", "sigv4", "work")
    assert c.models["anthropic"] == "claude-sonnet-5-5"  # untouched providers keep their defaults
    assert c.policy.permissions == "ask"


def test_unknown_provider_in_file_is_ignored(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text('provider = "nonsense"\n')
    assert OrcaConfig.load(p).provider == "anthropic"


def test_config_never_serializes_secrets():
    d = OrcaConfig().to_dict()
    assert set(d) == {"provider", "providers", "privacy", "policy", "ui"}
    text = str(d)
    assert "sk-" not in text and "AWS_BEARER_TOKEN_BEDROCK" not in text


def test_credential_env_var_precedence(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-from-env")
    assert get_credential("openai") == "sk-test-from-env"


def test_gemini_accepts_either_env_var(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "g-key")
    assert get_credential("gemini") == "g-key"


def test_credential_absent_returns_none(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("keyring.get_password", lambda service, key: None)
    assert get_credential("anthropic") is None


def test_keychain_failure_gives_a_helpful_error(monkeypatch):
    def boom(*a):
        raise RuntimeError("no backend")

    monkeypatch.setattr("keyring.set_password", boom)
    try:
        set_credential("openai", "x")
    except CredentialStoreError as exc:
        assert "export OPENAI_API_KEY" in str(exc)
    else:
        raise AssertionError("expected CredentialStoreError")


def test_needs_setup_only_without_config_on_a_tty(tmp_path, monkeypatch):
    import sys
    from orca import cli

    monkeypatch.setattr(cli, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    assert cli.needs_setup() is True
    (tmp_path / "config.toml").write_text("")
    assert cli.needs_setup() is False
    (tmp_path / "config.toml").unlink()
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    assert cli.needs_setup() is False


def test_config_cli_set_and_show(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from orca import cli, config

    monkeypatch.setattr(config, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(cli, "CONFIG_PATH", tmp_path / "config.toml")
    runner = CliRunner()
    assert runner.invoke(cli.app, ["config", "set", "provider", "gemini"]).exit_code == 0
    assert runner.invoke(cli.app, ["config", "set", "model", "gemini-4-neon"]).exit_code == 0
    assert runner.invoke(cli.app, ["config", "set", "model", "gpt-6.2-sol", "--provider", "openai"]).exit_code == 0
    shown = runner.invoke(cli.app, ["config", "show"]).output
    assert "gemini" in shown and "gemini-4-neon" in shown
    saved = OrcaConfig.load(tmp_path / "config.toml")
    assert saved.provider == "gemini" and saved.models["openai"] == "gpt-6.2-sol"
    assert runner.invoke(cli.app, ["config", "set", "provider", "nonsense"]).exit_code == 1
    assert runner.invoke(cli.app, ["config", "set", "permissions", "maybe"]).exit_code == 1
