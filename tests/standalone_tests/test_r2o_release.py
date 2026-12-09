# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise candidate wheel audits using synthetic nonexecutable ZIPs."""

import base64
import csv
import hashlib
import importlib.util
import io
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("r2o_release", ROOT / "tools/r2o_release.py")
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)
REV = "a" * 40
TREE = "b" * 40
LOCK = "c" * 64


def make_wheel(tmp, alter=None, bad_record=False, wrong_version=False):
    version = release.wheel_version(REV)
    name = "vllm-" + version
    dist = name + ".dist-info"
    files = {dist + "/METADATA": f"Name: vllm\nVersion: {version}\n\n".encode(),
             "vllm/_rocm_C.abi3.so": b"synthetic native fixture"}
    for p in release.LICENSES:
        files[f"{dist}/licenses/{p}"] = (ROOT / p).read_bytes()
    if alter:
        alter(files, dist)
    record = dist + "/RECORD"
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    for path, value in files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(value).digest()).rstrip(b"=").decode()
        writer.writerow([path, "sha256=" + digest, str(len(value))])
    writer.writerow([record, "", ""])
    files[record] = output.getvalue().encode()
    if bad_record:
        files["vllm/_rocm_C.abi3.so"] += b"tampered"
    wheel = tmp / ((name if not wrong_version else "vllm-0.12.0")
                   + "-cp312-cp312-linux_x86_64.whl")
    with zipfile.ZipFile(wheel, "w") as z:
        for path, value in files.items():
            z.writestr(path, value)
    return wheel


def test_version_tracks_upstream_and_candidate_commit():
    assert release.wheel_version(REV) == "0.34.1.dev0+r2o.0.12.1.rc1.rocm101.gaaaaaaaaaaaa"
    with pytest.raises(ValueError):
        release.wheel_version("HEAD")


def test_verified_wheel_binds_source_tree_lock_and_hash(tmp_path):
    wheel = make_wheel(tmp_path)
    result = release.audit(wheel, ROOT, REV, TREE, LOCK)
    assert result["status"] == "WHEEL_AUDIT_PASS"
    assert result["revision"] == REV and result["tree"] == TREE
    assert result["lock_sha256"] == LOCK
    assert result["wheel_sha256"] == hashlib.sha256(wheel.read_bytes()).hexdigest()


@pytest.mark.parametrize("change", ["license", "native", "unsafe", "metadata"])
def test_missing_or_invalid_members_rejected(tmp_path, change):
    def alter(files, dist):
        if change == "license":
            del files[dist + "/licenses/NOTICE"]
        elif change == "native":
            del files["vllm/_rocm_C.abi3.so"]
        elif change == "unsafe":
            files["../escape"] = b"bad"
        else:
            files[dist + "/METADATA"] = b"Name: vllm\nVersion: 0.12.0\n\n"
    with pytest.raises(ValueError):
        release.audit(make_wheel(tmp_path, alter), ROOT, REV, TREE, LOCK)


def test_corrupt_record_and_stale_version_rejected(tmp_path):
    with pytest.raises(ValueError, match="RECORD"):
        release.audit(make_wheel(tmp_path, bad_record=True), ROOT, REV, TREE, LOCK)
    with pytest.raises(ValueError, match="identity"):
        release.audit(make_wheel(tmp_path, wrong_version=True), ROOT, REV, TREE, LOCK)
