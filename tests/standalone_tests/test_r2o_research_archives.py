# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import importlib.util
import hashlib
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("r2o_research_archives",
                                             ROOT / "tools/r2o_research_archives.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_embedded_metadata_must_match_sidecar(tmp_path):
    path = tmp_path / "fixture-1-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("fixture-1.dist-info/METADATA", b"Name: fixture\nVersion: 1\n")
    row = {"size": path.stat().st_size, "artifact_sha256": mod.sha(path),
           "metadata_sha256": "a" * 64, "name": "fixture", "version": "1"}
    with pytest.raises(ValueError, match="sidecar"):
        mod.inspect(path, row)


def test_byte_and_sidecar_match_does_not_waive_wheel_policy(tmp_path):
    path = tmp_path / "fixture-1-py3-none-any.whl"
    raw = b"Name: fixture\nVersion: 1\n"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("fixture-1.dist-info/METADATA", raw)
    row = {"size": path.stat().st_size, "artifact_sha256": mod.sha(path),
           "metadata_sha256": hashlib.sha256(raw).hexdigest(),
           "name": "fixture", "version": "1"}
    result = mod.inspect(path, row)
    assert result["bytes_verified"] and result["metadata_sidecar_verified"]
    assert not result["wheel_policy_verified"]


def test_download_failure_is_explicit_and_partial_file_removed(tmp_path):
    row = {"name": "fixture", "version": "1", "file": "fixture-1-py3-none-any.whl",
           "size": 3, "artifact_sha256": "a" * 64, "url": "https://files.pythonhosted.org/f"}
    def failed(candidate, path, limit):
        path.write_bytes(b"x")
        raise OSError("synthetic error")
    result = mod.verify_one(row, tmp_path, failed)
    assert not result["bytes_verified"]
    assert result["status"] == "DOWNLOAD_OR_INSPECTION_BLOCKED"
    assert not list(tmp_path.iterdir())


def test_acquisition_manifest_is_not_an_approved_lock():
    row = {"name": "rocm", "version": "10.1.0", "file": "rocm-10.1.0.tar.gz",
           "url": "https://stable.repo.amd.com/rocm-10.1.0.tar.gz",
           "size": 1, "artifact_sha256": "a" * 64, "selected_extras": ["devel"]}
    manifest = mod.manifest({"rocm": row}, "torch_matched", "b" * 64, {})
    assert manifest["approval"] == "NOT_APPROVED"
    assert manifest["artifacts"][0]["kind"] == "selector_source_not_wheel"
    assert not manifest["selector_wheel_built"]


def test_legacy_scan_distinguishes_imports_from_text(tmp_path):
    path = tmp_path / "fixture.whl"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("fixture/a.py", "import pkg_resources\n")
        archive.writestr("fixture/b.py", "# pkg_resources is mentioned\n")
        archive.writestr("fixture/c.py", "import importlib\nimportlib.import_module('pkg_resources.foo')\n")
        archive.writestr("fixture/d.py", "from pkg_resources import resource_filename\n")
        archive.writestr("fixture/e.py", "from .pkg_resources import fixture\n")
    result = mod.legacy_refs(path)
    assert result["python_files_with_token"] == 5
    assert result["python_files_with_direct_import"] == 2
    assert result["python_files_with_literal_dynamic_import"] == 1
    assert result["status"] == "STATIC_TRIAGE_COMPLETE_NOT_RUNTIME_PROOF"


def test_legacy_scan_marks_unparsed_token_file(tmp_path):
    path = tmp_path / "fixture.whl"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("fixture/a.py", "import pkg_resources\ninvalid (")
    result = mod.legacy_refs(path)
    assert result["token_files_ast_blocked"] == 1
    assert result["status"] == "STATIC_TRIAGE_INCOMPLETE"
