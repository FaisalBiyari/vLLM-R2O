# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("r2o_release_preflight",
                                            ROOT / "tools/r2o_release_preflight.py")
pre = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pre)


def fixture(tmp_path):
    scope = ["alu", "gfx1030-qr"]
    core = {"wheel_sha256": "a" * 64, "lock_sha256": "b" * 64, "native_sha256": "c" * 64}
    cdna = {"wheel_sha256": "d" * 64, "lock_sha256": "e" * 64, "native_sha256": "f" * 64}
    companion, qr, manifest_hash = "1" * 64, "2" * 64, "3" * 64
    abi = {"wheel_sha256": core["wheel_sha256"],
           "modules": {"rocm_extension": {"sha256": core["native_sha256"]}},
           "companion": {"sha256": companion}}
    manifest = {"lock_sha256": core["lock_sha256"], "assets": [
        {"name": "alu_attn-1.0-cp312-cp312-linux_x86_64.whl", "sha256": companion},
        {"name": "qr_gfx1030_vllm031.so", "sha256": qr}]}
    index = {"gates": {}}
    for gate, row in pre.qualification.matrix(scope).items():
        report = {}
        if "profile" in row:
            report["runtime"] = dict(core if row["arch"] == "gfx1030" else cdna)
            report["runtime"]["companion_sha256"] = companion if row["profile"] == "gfx1030-alu" else "none"
            if row["profile"] == "gfx1030-qr":
                report["runtime"]["qr_sha256"] = qr
        elif "benchmark_tps" in row:
            report = {"candidate_" + key: val for key, val in
                      (core if row["arch"] == "gfx1030" else cdna).items()}
        elif gate in ("core-clean-install", "binary-abi-sbom", "dependency-lock"):
            report = dict(core)
        elif gate == "mi250-build-abi":
            report = dict(cdna)
        elif gate == "candidate-asset-review":
            report = {**core, "manifest_sha256": manifest_hash}
        elif gate == "alu-build-abi-license":
            report = {"companion_sha256": companion}
        elif gate == "gfx1030-qr-build-abi":
            report = {"qr_sha256": qr}
        path = tmp_path / (gate + ".json")
        path.write_text(json.dumps(report))
        index["gates"][gate] = {"evidence": [{"file": path.name}]}
    return manifest, manifest_hash, abi, index, scope


def test_exact_artifact_bindings_for_every_profile_and_benchmark(tmp_path):
    manifest, digest, abi, index, scope = fixture(tmp_path)
    builds = pre.check_binding(manifest, digest, abi, index, tmp_path, scope)
    assert set(builds) == {"gfx1030", "gfx90a"}
    for gate, field, value, nested in (
        ("w6800x-core", "wheel_sha256", "9" * 64, True),
        ("mi250-model-tp2", "lock_sha256", "9" * 64, True),
        ("w6800x-alu", "companion_sha256", "none", True),
        ("w6800x-qr-tp4", "qr_sha256", "9" * 64, True),
        ("mi250-performance", "candidate_native_sha256", "9" * 64, False),
        ("candidate-asset-review", "manifest_sha256", "9" * 64, False),
        ("dependency-lock", "lock_sha256", "9" * 64, False),
        ("binary-abi-sbom", "wheel_sha256", "9" * 64, False),
    ):
        path = tmp_path / (gate + ".json")
        original = path.read_text()
        data = json.loads(original)
        (data["runtime"] if nested else data)[field] = value
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError):
            pre.check_binding(manifest, digest, abi, index, tmp_path, scope)
        path.write_text(original)


def test_optional_assets_cannot_expand_reviewed_scope(tmp_path):
    manifest, digest, abi, index, scope = fixture(tmp_path)
    bad = copy.deepcopy(manifest)
    bad["assets"][0]["sha256"] = "9" * 64
    with pytest.raises(ValueError, match="ALU asset"):
        pre.check_binding(bad, digest, abi, index, tmp_path, scope)
    bad = copy.deepcopy(manifest)
    bad["assets"][1]["sha256"] = "9" * 64
    with pytest.raises(ValueError, match="QR asset"):
        pre.check_binding(bad, digest, abi, index, tmp_path, scope)
    with pytest.raises(ValueError, match="companion"):
        pre.check_binding(manifest, digest, abi, index, tmp_path, [])


def test_preflight_private_layout_separates_review_inputs_from_public_assets(tmp_path):
    source, assets, evidence = [tmp_path / name for name in ("source", "assets", "evidence")]
    for directory in (source, assets, evidence):
        directory.mkdir()
    manifest, index = tmp_path / "manifest.json", tmp_path / "private-index.json"
    pre.validate_private_layout(source, assets, manifest, index, evidence)
    for root in (source, assets, evidence):
        with pytest.raises(ValueError, match="outside"):
            pre.validate_private_layout(source, assets, manifest, root / "index.json", evidence)
        with pytest.raises(ValueError, match="outside"):
            pre.validate_private_layout(source, assets, root / "manifest.json", index, evidence)
    with pytest.raises(ValueError, match="distinct"):
        pre.validate_private_layout(source, assets, manifest, manifest, evidence)
    nested = assets / "private-evidence"
    nested.mkdir()
    with pytest.raises(ValueError, match="separated"):
        pre.validate_private_layout(source, assets, manifest, index, nested)
    alias = tmp_path / "alias"
    alias.symlink_to(assets, target_is_directory=True)
    with pytest.raises(ValueError, match="outside"):
        pre.validate_private_layout(source, assets, manifest, alias / "index.json", evidence)


@pytest.mark.parametrize("name", ["orjson", "ORJSON", "meteorjson_orjson"])
def test_release_preflight_blocks_unresolved_orjson_or_shim(name):
    with pytest.raises(ValueError, match="unresolved orjson security migration"):
        pre.require_reviewed_json_dependency({"wheels": [{"name": name, "version": "3.13.0"}]})


def test_release_preflight_allows_independent_json_library_identity():
    pre.require_reviewed_json_dependency({"wheels": [{"name": "meteorjson", "version": "3.13.0"}]})
