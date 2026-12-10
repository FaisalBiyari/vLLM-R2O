# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import hashlib
import importlib.util
import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("hosted_audit", ROOT / "tools/r2o_hosted_source_audit.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_exact_git_blob_inventory_and_inert_symlink(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    env = audit.isolated_env(tmp_path)

    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], env=env)

    git("init", "-q")
    git("config", "user.name", "Fixture")
    git("config", "user.email", "fixture@example.invalid")
    data = b"# SPDX-License-Identifier: Apache-2.0\ncommitted\n"
    (repo / "a.py").write_bytes(data)
    os.symlink("/not/a/real/path", repo / "link")
    git("add", ".")
    git("commit", "-qm", "fixture")
    revision = git("rev-parse", "HEAD").decode().strip()
    (repo / "a.py").write_bytes(b"dirty worktree")
    (repo / "untracked").write_text("not part of candidate")
    output = tmp_path / "source"
    rows = audit.source_inventory(repo, revision, env, output)
    assert [row["path"] for row in rows] == ["a.py", "link"]
    assert rows[0]["sha256"] == hashlib.sha256(data).hexdigest()
    assert rows[0]["spdx_header_observed"]
    assert (output / "a.py").read_bytes() == data
    assert not (output / "untracked").exists()
    assert rows[1]["mode"] == "120000"
    assert not (output / "link").is_symlink()
    assert (output / "link").read_text() == "/not/a/real/path"


@pytest.mark.parametrize("code, payload, expected", [
    (0, [], 0), (0, None, 0), (10, [{"Secret": "synthetic-fixture"}], 1),
    (10, [], None), (0, [{}], None), (1, [], None),
    (0, {"findings": []}, None), (10, ["not a record"], None),
])
def test_scan_report_contract(tmp_path, code, payload, expected):
    report = tmp_path / "report.json"
    report.write_text(json.dumps(payload))
    if expected is None:
        with pytest.raises(ValueError):
            audit.findings_count(report, code)
    else:
        assert audit.findings_count(report, code) == expected


def test_scan_missing_or_symlinked_report_rejected(tmp_path):
    path = tmp_path / "missing.json"
    with pytest.raises(ValueError):
        audit.findings_count(path, 0)
    target = tmp_path / "report.json"
    target.write_text("[]")
    path.symlink_to(target)
    with pytest.raises(ValueError):
        audit.findings_count(path, 0)


def test_origin_classification_counts_only(tmp_path):
    source = tmp_path / "source"
    current = {"unchanged.py": ("100644", "a"), "changed.py": ("100644", "b"),
               "new.py": ("100644", "c"), "source/unchanged.py": ("100644", "a")}
    base = {"unchanged.py": ("100644", "a"), "changed.py": ("100644", "a")}
    rows = [{"File": str(source / "unchanged.py"), "Secret": "fixture"},
            {"File": "source/changed.py"}, {"File": "new.py"},
            {"File": "source/unchanged.py"}, {"File": "../outside.py"},
            {"File": "/outside.py"}, {"File": None}]
    assert audit.source_origins(rows, base, current, source) == {
        "unchanged_at_upstream_base": 1, "different_or_new_path": 2,
        "unclassified": 4}
    commits = [{"Commit": "a"}, {"Commit": "b"}, {"Commit": "b"},
               {"Commit": "unknown"}, {"Commit": None}]
    assert audit.history_origins(commits, {"a"}, {"a", "b"}) == {
        "reachable_from_upstream_base": 1, "outside_upstream_base_history": 2,
        "unclassified": 2}


def test_private_locator_allowlist_and_history_exact_path(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    env = audit.isolated_env(tmp_path)
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], env=env)
    git("init", "-q")
    git("config", "user.name", "Fixture")
    git("config", "user.email", "fixture@example.invalid")
    (repo / "fixture.py").write_text("synthetic example\n")
    git("add", ".")
    git("commit", "-qm", "fixture")
    rev = git("rev-parse", "HEAD").decode().strip()
    blob = git("rev-parse", "HEAD:fixture.py").decode().strip()
    row = {"File": "fixture.py", "Commit": rev, "RuleID": "generic-api-key",
           "StartLine": 1, "EndLine": 1, "Secret": "fixture-data",
           "Match": "private example", "Author": "fixture"}
    candidate = {"fixture.py": ("100644", blob)}
    loc = audit.private_locators(repo, env, rev, tmp_path / "source", [row], [row],
                                 {}, candidate, set(), {rev})
    expected = {"commit": rev, "blob": blob, "rule": "generic-api-key",
                "first_line": 1, "last_line": 1}
    assert loc == {"current": [expected], "history": [expected],
                   "current_unlocated": 0, "history_unlocated": 0}
    assert "fixture" not in json.dumps(loc)
    for change in ({"RuleID": "bad\nvalue"}, {"StartLine": True},
                   {"EndLine": 0}, {"File": "../fixture.py"},
                   {"File": ":(glob)*"}):
        bad = {**row, **change}
        loc = audit.private_locators(repo, env, rev, tmp_path / "source", [bad], [bad],
                                     {}, candidate, set(), {rev})
        assert loc == {"current": [], "history": [],
                       "current_unlocated": 1, "history_unlocated": 1}
    assert audit.private_locators(repo, env, rev, tmp_path / "source", [row], [row],
                                  candidate, candidate, {rev}, {rev}) == {
        "current": [], "history": [], "current_unlocated": 0, "history_unlocated": 0}
