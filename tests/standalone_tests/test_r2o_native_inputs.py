# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import r2o_native_inputs as mod


def lock_fixture():
    text = 'version = 4\n[[package]]\nname = "fixture"\nversion = "1.0.0"\n'
    text += f'source = "{mod.REGISTRY}"\nchecksum = "{"a" * 64}"\n'
    text += '[[package]]\nname = "vllm-fixture"\nversion = "0.1.0"\n'
    for name, (version, url, selector, commit) in mod.GIT_PINS.items():
        text += f'[[package]]\nname = "{name}"\nversion = "{version}"\nsource = "git+{url}?{selector}#{commit}"\n'
    return text.encode()


def test_exact_registry_and_git_inputs():
    rows = mod.parse_lock(lock_fixture())
    assert len(rows["registry"]) == len(rows["workspace"]) == 1
    assert len(rows["git"]) == 3
    assert rows["registry"][0]["url"] == "https://static.crates.io/crates/fixture/fixture-1.0.0.crate"
    assert rows["registry"][0]["sha256"] == "a" * 64


@pytest.mark.parametrize("old,new", [(b'version = 4', b'version = 3'), (b'a' * 64, b'a' * 63),
    (b'1b6197354e498b1dfb6e2647b2c68e4d11eaf5b5', b'0' * 40),
    (b'https://github.com/rust-lang/crates.io-index', b'https://example.invalid/index'),
    (b'vllm-fixture', b'external-workspace'), (b'name = "fixture"', b'name = "../fixture"')])
def test_invalid_lock_input_rejected(old, new):
    with pytest.raises(ValueError):
        mod.parse_lock(lock_fixture().replace(old, new))


def test_duplicate_and_missing_git_pins_rejected():
    raw = lock_fixture()
    with pytest.raises(ValueError):
        mod.parse_lock(raw + raw[raw.rfind(b'[[package]]'):])
    with pytest.raises(ValueError):
        mod.parse_lock(raw[:raw.rfind(b'[[package]]')])


def test_rust_minor_channel_is_not_exact_toolchain():
    assert mod.toolchain(b'[toolchain]\nchannel = "1.95"\n')["exact_patch_pinned"] is False
    assert mod.toolchain(b'[toolchain]\nchannel = "1.95.0"\n')["exact_patch_pinned"] is True
    with pytest.raises(ValueError):
        mod.toolchain(b'[toolchain]\nchannel = "stable"\n')


def vendor_fixture():
    files = [{"path": f"fixture_{i}.py", "mode": "100644", "git_blob": f"{i:040x}"} for i in range(47)]
    manifest = {"schema": 1, "repository": "https://github.com/ROCm/triton",
                "source_directory": "python/triton_kernels/triton_kernels", "revision": mod.TRITON_REVISION,
                "license_blob": mod.TRITON_LICENSE, "files": files}
    entries = {r["path"]: (r["mode"], r["git_blob"]) for r in files}
    entries["LICENSE"] = ("100644", mod.TRITON_LICENSE)
    return manifest, entries


def test_vendor_inventory_rejects_additions_and_modified_blob():
    manifest, entries = vendor_fixture()
    raw = json.dumps(manifest).encode()
    assert mod.vendor_inventory(raw, entries)["python_file_count"] == 47
    entries["unexpected.py"] = ("100644", "a" * 40)
    with pytest.raises(ValueError):
        mod.vendor_inventory(raw, entries)
    entries.pop("unexpected.py")
    entries["fixture_0.py"] = ("100644", "a" * 40)
    with pytest.raises(ValueError):
        mod.vendor_inventory(raw, entries)


def test_reviewed_repository_native_inputs():
    revision = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    plan = mod.make_plan(ROOT, revision)
    assert plan["registry_count"] == 606 and plan["git_count"] == 3 and plan["workspace_count"] == 15
    assert plan["triton_vendor"]["committed_inventory_matches"] is True
    assert plan["rust_toolchain"]["exact_patch_pinned"] is False
    assert plan["approval"] == "NOT_APPROVED" and plan["registry_archives_downloaded"] is False
    assert plan["native_abi_qualified"] is False and plan["gpu_qualified"] is False
