from orca.agent.tools import ToolExecutor, validate_input
from orca.privacy import PrivacyShield
from orca.privacy.gateway import PrivacyGateway


def ex(tmp_path):
    return ToolExecutor(tmp_path, PrivacyGateway(tmp_path, PrivacyShield(use_classifier=False)))


def test_validate_input():
    assert validate_input("Read", {"file_path": "a"}) is None
    assert "Missing" in validate_input("Read", {})
    assert "must be integer" in validate_input("Read", {"file_path": "a", "limit": "5"})
    assert "must be integer" in validate_input("Read", {"file_path": "a", "limit": True})
    assert "one of" in validate_input("Grep", {"pattern": "x", "output_mode": "nope"})
    assert "Unknown tool" in validate_input("Nope", {})


def test_read_numbers_lines_and_pages(tmp_path):
    (tmp_path / "f.txt").write_text("\n".join(f"line{i}" for i in range(1, 11)))
    out = ex(tmp_path).execute("Read", {"file_path": "f.txt", "offset": 3, "limit": 2})
    assert out.ok and "     3\tline3" in out.output and "     4\tline4" in out.output
    assert "line5" not in out.output and "more lines" in out.output


def test_read_rejects_paths_outside_the_project(tmp_path):
    out = ex(tmp_path).execute("Read", {"file_path": "../../etc/passwd"})
    assert not out.ok and "outside" in out.output


def test_read_secret_file_withheld(tmp_path):
    (tmp_path / "server.pem").write_text("-----BEGIN PRIVATE KEY-----\nabc")
    out = ex(tmp_path).execute("Read", {"file_path": "server.pem"})
    assert out.withheld and "BEGIN" not in out.output


def test_edit_unique_replace_all_and_diff(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\ny = 1\n")
    e = ex(tmp_path)
    assert not e.execute("Edit", {"file_path": "a.py", "old_string": "= 1", "new_string": "= 2"}).ok
    done = e.execute("Edit", {"file_path": "a.py", "old_string": "x = 1", "new_string": "x = 9"})
    assert done.ok and "+x = 9" in done.diff and (tmp_path / "a.py").read_text() == "x = 9\ny = 1\n"
    assert e.execute("Edit", {"file_path": "a.py", "old_string": "= ", "new_string": ":", "replace_all": True}).ok


def test_write_creates_parents(tmp_path):
    assert ex(tmp_path).execute("Write", {"file_path": "d/e/f.txt", "content": "hi\n"}).ok
    assert (tmp_path / "d/e/f.txt").read_text() == "hi\n"


def test_glob_skips_junk_dirs_and_sorts(tmp_path):
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "x.js").write_text("")
    (tmp_path / "a.js").write_text("")
    out = ex(tmp_path).execute("Glob", {"pattern": "**/*.js"})
    assert out.output == "a.js"


def test_grep_modes_and_secret_files_skipped(tmp_path):
    (tmp_path / "a.py").write_text("needle\nhay\nneedle\n")
    (tmp_path / ".env").write_text("needle=1\n")
    e = ex(tmp_path)
    content = e.execute("Grep", {"pattern": "needle"})
    assert content.output.splitlines() == ["a.py:1:needle", "a.py:3:needle"] and content.withheld
    assert e.execute("Grep", {"pattern": "needle", "output_mode": "count"}).output == "a.py:2"
    assert e.execute("Grep", {"pattern": "NEEDLE", "output_mode": "files_with_matches", "case_insensitive": True}).output == "a.py"
    assert not e.execute("Grep", {"pattern": "("}).ok


def test_bash_runs_in_root_and_reports_failure(tmp_path):
    (tmp_path / "hello.txt").write_text("x")
    e = ex(tmp_path)
    assert "hello.txt" in e.execute("Bash", {"command": "ls"}).output
    bad = e.execute("Bash", {"command": "exit 3"})
    assert not bad.ok and "exit code 3" in bad.output


def test_preview_shows_diff_and_command(tmp_path):
    (tmp_path / "a.py").write_text("one\ntwo\n")
    e = ex(tmp_path)
    assert "-one" in e.preview("Edit", {"file_path": "a.py", "old_string": "one", "new_string": "uno"})
    assert e.preview("Bash", {"command": "rm -rf build"}) == "rm -rf build"
    assert "new file" in e.preview("Write", {"file_path": "n.txt", "content": "x"})


def test_describe_labels(tmp_path):
    e = ex(tmp_path)
    assert e.describe("Read", {"file_path": "./src/../a.py"}) == "a.py"
    assert e.describe("Grep", {"pattern": "foo"}) == '"foo"'
    assert e.describe("Bash", {"command": "ls", "description": "List files"}) == "List files"
