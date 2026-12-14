from pathlib import Path

from orca.privacy import PrivacyShield
from orca.privacy.gateway import PrivacyGateway


def gw(root: Path, **kw) -> PrivacyGateway:
    return PrivacyGateway(root, PrivacyShield(use_classifier=False), **kw)


def test_default_local_only_patterns(tmp_path):
    g = gw(tmp_path)
    for name in (".env", ".env.production", "prod.env", "server.pem", "id_rsa", "x/.ssh/config",
                 ".aws/credentials", "terraform.tfstate", ".npmrc", "secrets.yaml"):
        assert g.is_local_only(name), name
    for name in ("app.py", "README.md", ".env.example", ".env.sample", "src/envelope.py"):
        assert not g.is_local_only(name), name


def test_orcaignore_and_config_patterns(tmp_path):
    (tmp_path / ".orcaignore").write_text("# comment\nprivate/\n*.sqlite\nnotes/diary.md\n")
    g = gw(tmp_path, extra_local_only=["*.secret"])
    assert g.is_local_only("private/anything.txt")
    assert g.is_local_only("data/app.sqlite")
    assert g.is_local_only("notes/diary.md")
    assert g.is_local_only("a.secret")
    assert not g.is_local_only("notes/todo.md")


def test_env_names_only_hides_values(tmp_path):
    g = gw(tmp_path)
    out = g.env_names_only("# comment\nSTRIPE_KEY=sk_live_abc123456\nexport DB_URL='postgres://u:p@h/db'\n")
    assert "STRIPE_KEY" in out and "DB_URL" in out
    assert "sk_live_abc123456" not in out and "postgres" not in out and "comment" not in out


def test_values_from_env_files_are_masked_everywhere(tmp_path):
    (tmp_path / ".env").write_text("DB_PASSWORD=hunter2hunter2\nDEBUG=true\nPORT=80\n")
    g = gw(tmp_path)
    masked = g.outbound("connect with hunter2hunter2 on port 80, debug true")
    assert "hunter2hunter2" not in masked.masked_text
    assert "port 80" in masked.masked_text and "debug true" in masked.masked_text  # trivial values are not secrets
    assert g.inbound(masked.masked_text) == "connect with hunter2hunter2 on port 80, debug true"


def test_secret_named_environment_variables_are_known_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("MY_SERVICE_TOKEN", "tok_abcdef123456")
    g = gw(tmp_path)
    assert "tok_abcdef123456" not in g.outbound("curl -H 'x: tok_abcdef123456'").masked_text


def test_inbound_restores_nested_inputs(tmp_path):
    g = gw(tmp_path)
    masked = g.outbound("mail ana@example.com")
    ph = masked.masked_text.split()[-1]
    assert g.inbound({"a": [f"to {ph}", 3], "b": {"c": ph}}) == {
        "a": ["to ana@example.com", 3],
        "b": {"c": "ana@example.com"},
    }


def test_stats_count_masked(tmp_path):
    g = gw(tmp_path)
    g.outbound("a@b.com and c@d.com")
    assert g.stats.masked == 2
    g.stats.reset()
    assert g.stats.masked == 0


def test_local_only_files_listing(tmp_path):
    (tmp_path / ".env").write_text("A=1")
    (tmp_path / "keys").mkdir()
    (tmp_path / "keys" / "x.pem").write_text("-")
    (tmp_path / "app.py").write_text("")
    assert gw(tmp_path).local_only_files() == [".env", "keys/x.pem"]
