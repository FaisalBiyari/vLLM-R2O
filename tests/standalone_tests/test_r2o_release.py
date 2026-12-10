# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise candidate wheel audits using synthetic nonexecutable ZIPs."""

import base64
import csv
import hashlib
import importlib.util
import io
import json
import struct
import subprocess
import zipfile
from pathlib import Path
from types import SimpleNamespace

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
    metadata = (f"Metadata-Version: 2.4\nName: vllm\nVersion: {version}\n"
                "License-Expression: Apache-2.0\n"
                + "".join(f"License-File: {p}\n" for p in release.LICENSES) + "\n")
    native = bytearray(64)
    native[:7] = b"\x7fELF\x02\x01\x01"
    struct.pack_into("<HHI", native, 16, 3, 62, 1)
    files = {dist + "/METADATA": metadata.encode(),
             dist + "/WHEEL": b"Wheel-Version: 1.0\nRoot-Is-Purelib: false\nTag: cp312-cp312-linux_x86_64\n",
             "vllm/_rocm_C.abi3.so": bytes(native)}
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


@pytest.mark.parametrize("change,match", [
    ("missing-wheel", "WHEEL"),
    ("purelib", "native WHEEL"),
    ("wrong-tag", "WHEEL tags"),
    ("duplicate-tag", "duplicate WHEEL tag"),
    ("bad-wheel-version", "native WHEEL"),
    ("dist-info", "dist-info identity"),
    ("wrong-elf", "ELF shared object"),
    ("missing-license-declaration", "license declarations"),
    ("file-ancestor", "file ancestor"),
])
def test_malformed_wheel_rejected_even_with_valid_record(tmp_path, change, match):
    def alter(files, dist):
        wheel = dist + "/WHEEL"
        if change == "missing-wheel":
            del files[wheel]
        elif change == "purelib":
            files[wheel] = files[wheel].replace(b"false", b"true")
        elif change == "wrong-tag":
            files[wheel] = files[wheel].replace(b"cp312-cp312", b"cp311-cp311")
        elif change == "duplicate-tag":
            files[wheel] += b"Tag: cp312-cp312-linux_x86_64\n"
        elif change == "bad-wheel-version":
            files[wheel] = files[wheel].replace(b"1.0", b"2.0")
        elif change == "dist-info":
            files["other-1.0.dist-info/WHEEL"] = files[wheel]
        elif change == "wrong-elf":
            files["vllm/_rocm_C.abi3.so"] = b"x" * 64
        elif change == "missing-license-declaration":
            path = dist + "/METADATA"
            files[path] = files[path].replace(b"License-Expression: Apache-2.0\n", b"")
        else:
            files["vllm"] = b"not a directory"
    with pytest.raises(ValueError, match=match):
        release.audit(make_wheel(tmp_path, alter), ROOT, REV, TREE, LOCK)


def test_input_identity_checks_actual_checkout_and_lock(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(source), "-c", "user.name=fixture",
             "-c", "user.email=fixture@example.invalid", "-c", "commit.gpgsign=false",
             *args], text=True).strip()
    git("init", "-q")
    (source / "tracked").write_text("original")
    git("add", ".")
    git("commit", "-qm", "fixture")
    rev, tree = git("rev-parse", "HEAD"), git("rev-parse", "HEAD^{tree}")
    lock_file = tmp_path / "lock.json"
    lock_file.write_text("{}")
    digest = hashlib.sha256(lock_file.read_bytes()).hexdigest()
    release.verify_inputs(source, rev, tree, lock_file, digest)
    with pytest.raises(ValueError, match="commit mismatch"):
        release.verify_inputs(source, REV, tree, lock_file, digest)
    with pytest.raises(ValueError, match="tree mismatch"):
        release.verify_inputs(source, rev, TREE, lock_file, digest)
    with pytest.raises(ValueError, match="lock digest mismatch"):
        release.verify_inputs(source, rev, tree, lock_file, LOCK)
    (source / "tracked").write_text("changed")
    with pytest.raises(ValueError, match="dirty"):
        release.verify_inputs(source, rev, tree, lock_file, digest)


def test_loaded_member_must_match_exact_audited_bytes_and_location(tmp_path):
    wheel = make_wheel(tmp_path)
    site = tmp_path / "site"
    (site / "vllm").mkdir(parents=True)
    target = site / "vllm/_rocm_C.abi3.so"
    with zipfile.ZipFile(wheel) as archive:
        target.write_bytes(archive.read("vllm/_rocm_C.abi3.so"))
    result = release.loaded_member(wheel, target, site, r"vllm/_rocm_C\.abi3\.so")
    assert result["sha256"] == hashlib.sha256(target.read_bytes()).hexdigest()
    target.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="differs"):
        release.loaded_member(wheel, target, site, r"vllm/_rocm_C\.abi3\.so")
    outside = tmp_path / "outside.so"
    outside.write_bytes(b"wrong")
    with pytest.raises(ValueError):
        release.loaded_member(wheel, outside, site, r"vllm/_rocm_C\.abi3\.so")


def test_native_contract_does_not_call_compute_operators():
    def forbidden(*args):
        raise AssertionError("compute operator must never run during import gate")
    operators = SimpleNamespace(rdna2_graph_output_abi=lambda: 2,
        **{name: forbidden for name in ("wvSplitK", "gptq_gemm_rdna2",
                                        "gptq_gemm_rdna2_prefill", "gemma_rms_norm",
                                        "fused_add_gemma_rms_norm")})
    alu = SimpleNamespace(DECODE_ABI_VERSION=3, ATTENTION_INTEGRATION_ABI=1,
                          fwd_varlen=forbidden, dec=forbidden)
    assert release.native_contract(operators, alu)["alu"] == {
        "decode_abi": 3, "attention_integration_abi": 1}
    alu.ATTENTION_INTEGRATION_ABI = True
    with pytest.raises(ValueError, match="ALU decode"):
        release.native_contract(operators, alu)
    operators.rdna2_graph_output_abi = lambda: 1
    with pytest.raises(ValueError, match="graph-output"):
        release.native_contract(operators)
    operators.rdna2_graph_output_abi = lambda: 2
    operators.wvSplitK = None
    with pytest.raises(ValueError, match="missing operator"):
        release.native_contract(operators)


def bundle_fixture(tmp_path):
    assets = tmp_path / "assets"
    assets.mkdir()
    lock = assets / "r2o-install-lock.json"
    lock_spec = importlib.util.spec_from_file_location(
        "r2o_test_manifest_lock", ROOT / "tools/r2o_install_lock.py")
    validator = importlib.util.module_from_spec(lock_spec)
    lock_spec.loader.exec_module(validator)
    rows = []
    for name in sorted(validator.REQUIRED):
        version = validator.ALL_PINS.get(name, "1.0")
        rows.append({"name": name, "version": version,
                     "file": name.replace("-", "_") + f"-{version}-py3-none-any.whl",
                     "sha256": "a" * 64})
    lock.write_text(json.dumps({"schema": 1, "profile": validator.PROFILE, "wheels": rows}))
    digest = hashlib.sha256(lock.read_bytes()).hexdigest()
    wheel = make_wheel(assets)
    audit_info = release.audit(wheel, ROOT, REV, TREE, digest)
    (assets / "wheel-audit.json").write_text(json.dumps(audit_info))
    abi_info = {"schema": 1, "status": "NATIVE_ABI_PASS", "revision": REV,
                "tree": TREE, "lock_sha256": digest, "version": audit_info["version"],
                "wheel_sha256": audit_info["wheel_sha256"],
                "scope": "import_and_interface_only",
                "abi": {"graph_output_abi": 2}, "companion": None}
    (assets / "native-abi.json").write_text(json.dumps(abi_info))
    return assets, digest, wheel


def test_manifest_exact_inventory_and_independent_digest(tmp_path):
    assets, digest, wheel = bundle_fixture(tmp_path)
    names = [p.name for p in assets.iterdir()]
    data = release.bundle_manifest(assets, REV, TREE, digest, names)
    assert data["assets"] == sorted(data["assets"], key=lambda row: row["name"])
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(data, sort_keys=True))
    manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert release.verify_bundle(assets, manifest, manifest_sha, REV, TREE, digest) == data
    with pytest.raises(ValueError, match="manifest digest"):
        release.verify_bundle(assets, manifest, LOCK, REV, TREE, digest)
    (assets / "unexpected.txt").write_text("not approved")
    with pytest.raises(ValueError, match="approved inventory"):
        release.verify_bundle(assets, manifest, manifest_sha, REV, TREE, digest)
    (assets / "unexpected.txt").unlink()
    with wheel.open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="wheel digest"):
        release.verify_bundle(assets, manifest, manifest_sha, REV, TREE, digest)


def test_manifest_rejects_wrong_revision_evidence_and_symlinks(tmp_path):
    assets, digest, _ = bundle_fixture(tmp_path)
    names = [p.name for p in assets.iterdir()]
    with pytest.raises(ValueError, match="evidence identity"):
        release.bundle_manifest(assets, "f" * 40, TREE, digest, names)
    target = tmp_path / "external"
    target.write_text("not a regular release file")
    (assets / "extra.txt").symlink_to(target)
    with pytest.raises(ValueError, match="regular artifact"):
        release.bundle_manifest(assets, REV, TREE, digest, [*names, "extra.txt"])


def test_manifest_rejects_unqualified_companion_wheel(tmp_path):
    assets, digest, _ = bundle_fixture(tmp_path)
    companion = assets / "alu_attn-0.13.1-cp312-cp312-linux_x86_64.whl"
    companion.write_bytes(b"historical unqualified companion")
    with pytest.raises(ValueError, match="unqualified companion"):
        release.bundle_manifest(assets, REV, TREE, digest,
                                [p.name for p in assets.iterdir()])


def test_qr_interface_requires_exact_profile_capacity_and_full_api():
    def forbidden(*args):
        raise AssertionError("collective must not run during ABI gate")
    native = SimpleNamespace(qr_abi_version=lambda: 1,
                             qr_profile=lambda: "gfx1030-fp16-fp-v1",
                             qr_max_size=lambda: 327680,
                             qr_all_reduce=forbidden)
    methods = ("qr_abi_version", "qr_profile", "qr_max_size", "qr_all_reduce")
    assert release.qr_interface(native, methods)["abi"] == 1
    native.qr_max_size = lambda: 1
    with pytest.raises(ValueError, match="capacity"):
        release.qr_interface(native, methods)
    native.qr_max_size = lambda: 327680
    native.qr_all_reduce = None
    with pytest.raises(ValueError, match="missing QuickReduce"):
        release.qr_interface(native, methods)


def test_manifest_rejects_unqualified_standalone_native_asset(tmp_path):
    assets, digest, _ = bundle_fixture(tmp_path)
    (assets / "qr_gfx1030_vllm031.so").write_bytes(b"unqualified")
    with pytest.raises(ValueError, match="standalone native"):
        release.bundle_manifest(assets, REV, TREE, digest,
                                [p.name for p in assets.iterdir()])


def test_manifest_rejects_semantically_invalid_lock_even_if_hash_and_reports_match(tmp_path):
    assets, _, wheel = bundle_fixture(tmp_path)
    lock = assets / "r2o-install-lock.json"
    lock.write_text('{"wheels":[]}')
    digest = release.file_sha(lock)
    for name in ("wheel-audit.json", "native-abi.json"):
        path = assets / name
        report = json.loads(path.read_text())
        report["lock_sha256"] = digest
        path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="lock schema|wheel list"):
        release.bundle_manifest(assets, REV, TREE, digest,
                                [p.name for p in assets.iterdir()])
