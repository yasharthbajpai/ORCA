import pytest

from orca.tools.fs import PathEscapeError, edit_file, list_dir, read_file, resolve_in_sandbox, write_file


def test_resolve_in_sandbox_allows_relative_path(tmp_path):
    (tmp_path / "a.txt").write_text("hi")
    resolved = resolve_in_sandbox(tmp_path, "a.txt")
    assert resolved == (tmp_path / "a.txt").resolve()


def test_resolve_in_sandbox_rejects_parent_escape(tmp_path):
    with pytest.raises(PathEscapeError):
        resolve_in_sandbox(tmp_path, "../../etc/passwd")


def test_resolve_in_sandbox_rejects_absolute_outside_root(tmp_path):
    with pytest.raises(PathEscapeError):
        resolve_in_sandbox(tmp_path, "/etc/passwd")


def test_read_file_roundtrip(tmp_path):
    (tmp_path / "f.txt").write_text("hello world")
    result = read_file(tmp_path, "f.txt")
    assert result.ok
    assert result.output == "hello world"


def test_read_file_missing(tmp_path):
    result = read_file(tmp_path, "nope.txt")
    assert not result.ok


def test_read_file_escape_rejected(tmp_path):
    result = read_file(tmp_path, "../outside.txt")
    assert not result.ok
    assert "outside" in result.output.lower() or "resolve" in result.output.lower()


def test_write_file_requires_confirmation_flag(tmp_path):
    result = write_file(tmp_path, "new.txt", "content")
    assert result.ok
    assert result.needs_confirmation
    assert (tmp_path / "new.txt").read_text() == "content"


def test_edit_file_unique_replace(tmp_path):
    (tmp_path / "f.txt").write_text("hello world")
    result = edit_file(tmp_path, "f.txt", "world", "orca")
    assert result.ok
    assert (tmp_path / "f.txt").read_text() == "hello orca"


def test_edit_file_fails_on_non_unique_match(tmp_path):
    (tmp_path / "f.txt").write_text("dup dup dup")
    result = edit_file(tmp_path, "f.txt", "dup", "x")
    assert not result.ok
    assert "unique" in result.output.lower()


def test_edit_file_fails_on_no_match(tmp_path):
    (tmp_path / "f.txt").write_text("hello")
    result = edit_file(tmp_path, "f.txt", "missing", "x")
    assert not result.ok


def test_list_dir(tmp_path):
    (tmp_path / "a.txt").write_text("")
    (tmp_path / "sub").mkdir()
    result = list_dir(tmp_path, ".")
    assert result.ok
    assert "a.txt" in result.output
    assert "sub" in result.output
