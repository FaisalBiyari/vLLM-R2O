# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify the reviewed vendored source inventory and distribution notices."""

import hashlib
import json
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / "vllm/third_party/triton_kernels"


def blob_sha(path):
    data = path.read_bytes()
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def test_triton_sources_and_license_match_reviewed_inventory():
    manifest = json.loads((ROOT / "docs/R2O_TRITON_VENDOR.json").read_text())
    assert manifest["schema"] == 1
    assert manifest["revision"] == "669b31acc1dd1b3fd93286afd5db67f65d9f7557"
    assert manifest["license_blob"] == "1d0238e86b1b43e123c9eb136eb0b2c0e1658d63"
    assert blob_sha(VENDOR / "LICENSE") == manifest["license_blob"]
    expected = {row["path"]: row for row in manifest["files"]}
    actual = {p.relative_to(VENDOR).as_posix() for p in VENDOR.rglob("*.py")}
    assert len(expected) == 47 and actual == set(expected)
    for path, row in expected.items():
        item = VENDOR / path
        assert item.is_file() and not item.is_symlink()
        assert blob_sha(item) == row["git_blob"], path
        assert row["mode"] in ("100644", "100755")
        assert bool(item.stat().st_mode & 0o111) == (row["mode"] == "100755")


def test_source_distribution_declares_required_notices():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    required = {"LICENSE", "NOTICE", "vllm/third_party/triton_kernels/LICENSE",
                "vllm/third_party/flash_linear_attention/LICENSE"}
    assert required <= set(project["license-files"])
    manifest = (ROOT / "MANIFEST.in").read_text().splitlines()
    for path in required:
        assert (ROOT / path).is_file()
        assert "include " + path in manifest
    assert project["name"] == "vllm"
    assert project["urls"]["Homepage"] == "https://github.com/FaisalBiyari/vLLM-R2O"
