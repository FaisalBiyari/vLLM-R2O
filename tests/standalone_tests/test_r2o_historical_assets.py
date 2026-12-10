# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import hashlib
import importlib.util
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("r2o_historical_assets",
                                            ROOT / "tools/r2o_historical_assets.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_historical_hash_and_manifest_validation(tmp_path, monkeypatch):
    file = tmp_path / "fixture-1-py3-none-any.whl"
    file.write_bytes(b"test")
    sums = tmp_path / "SHA256SUMS.txt"
    sums.write_text(hashlib.sha256(b"test").hexdigest() + "  " + file.name + "\n")
    def row(path):
        return path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(mod, "ASSETS", {p.name: row(p) for p in (file, sums)})
    assert mod.inspect_sum_manifest(tmp_path) == {file.name: row(file)[1]}
    file.write_bytes(b"oops")
    with pytest.raises(ValueError, match="digest"):
        mod.inspect_sum_manifest(tmp_path)
    file.write_bytes(b"test")
    (tmp_path / "other").touch()
    with pytest.raises(ValueError, match="inventory"):
        mod.inspect_sum_manifest(tmp_path)


def test_unsafe_archive_is_not_extracted(tmp_path):
    path = tmp_path / "fixture-1-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("../escape", "not executable")
    report, detail = mod.inspect_wheel(path, tmp_path)
    assert report["status"] == "ARCHIVE_INSPECTION_BLOCKED"
    assert not (tmp_path.parent / "escape").exists()
    assert detail["native"] == []


def test_inert_indicators_and_format_detection():
    assert mod.magic(b"\x89PNG\r\n\x1a\n") == "PNG"
    assert mod.magic(b"\x7fELF") == "ELF"
    assert mod.indicators(b"\0/home/fixture/file\0http://fixture.local/test") == {
        "local_dns_name": 1, "user_home_path": 1}


def test_manifest_requires_exact_assets_not_empty_directory(tmp_path):
    with pytest.raises(ValueError, match="inventory"):
        mod.inspect_sum_manifest(tmp_path)
