# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import r2o_stage1_candidate_receipt as mod


@pytest.fixture
def evidence():
    versions = {"setuptools": "84.1.0", "apache-tvm-ffi": "0.1.16",
                "triton": "3.8.0+rocm10.1.0", "torch-c-dlpack-ext": "0.1.5+r2o.rocm101.torch213",
                "meteorjson": "3.13.0"}
    versions.update({f"fixture-{n}": "1.0" for n in range(222)})
    graph = {n: {"name": n, "version": v, "file": f"{n.replace('-', '_')}-{v}-py3-none-any.whl",
                 "size": 100, "artifact_sha256": mod.sha(n.encode()), "selected_extras": []}
             for n, v in versions.items()}
    rev, image = "f" * 40, "pinned-image"
    fields = {"name": "vllm", "version": "0.0.0+r2o.metadata.research", "backend_return_verified": True,
              "raw_metadata_sha256": "a" * 64, "requires_python": ">=3.12", "provides_extra": ["audio"],
              "requires_dist": [{"name": n, "specifier": v, "marker": None, "extras": []}
                                for n, v in sorted(mod.MIGRATIONS)]}
    base = {"source_snapshot_sha256": "b" * 64, "results": [{"metadata": fields}]}
    changed = {p: {"before_sha256": "c" * 64, "after_sha256": "d" * 64} for p in mod.OVERLAY_PATHS}
    manifest = mod.candidate_manifest(graph)
    required = 2 * mod.GIB + 100 + mod.GIB + 4096
    report = {"status": mod.DISK, "approval": "NOT_APPROVED", **dict.fromkeys(mod.FLAGS, False),
              "wheel_manifest": manifest, "manifest_sha256": mod.sha(mod.encoded_json(manifest)),
              "requirements_sha256": mod.sha(mod.requirement_bytes(manifest["artifacts"])),
              "artifact_count": 227, "verified_wheel_count": 227, "failed_wheels": [], "archive_bytes": 22700,
              "expanded_bytes": 2 * mod.GIB, "largest_wheel_expanded_bytes": 100,
              "sdk_nested_expansion_bytes": 0, "required_free_bytes": required,
              "observed_free_bytes": required - 123, "additional_free_bytes_required": 123,
              "source_overlay": {"base_revision": rev, "base_snapshot_sha256": "b" * 64,
                                  "candidate_snapshot_sha256": "e" * 64, "tracked_source_changed": False,
                                  "scope": "private_rocm_research_only", "modified_files": copy.deepcopy(changed),
                                  "planned_installer_policy": {n: versions[n] for n in list(versions)[:5]} |
                                  {"historical_torch_triton_exception": "NOT_PERMITTED", "production_policy_applied": False}}}
    return report, graph, base, rev, changed, image


def verify(args):
    return mod.check_candidate_install(*args)


def successful(args):
    r, graph, base, _, _, image = args
    import json
    m = copy.deepcopy(base["results"][0]["metadata"])
    for row in m["requires_dist"]:
        row["specifier"] = "==" + graph[row["name"]]["version"]
    m["requires_dist"].sort(key=lambda row: json.dumps(row, sort_keys=True))
    r.update(status=mod.PASS, prelaunch_free_bytes=r["required_free_bytes"], observed_free_bytes=r["required_free_bytes"],
             additional_free_bytes_required=0, network_isolated=True, oci_image=image,
             sandbox="restricted_oci", exit=0, actual_metadata_matches_reviewed_overlay=True, actual_metadata=m,
             install_receipt={"phase": "METADATA_WRITTEN", "installed_count": 227,
                              "origin_count": 227, "pip_check": True})
    return args


def test_disk_block_is_not_install_pass(evidence):
    assert verify(evidence) == {"status": "DISK_BLOCKED_CONSISTENT_NOT_APPROVED",
                                "full_install_pass": False, "additional_free_bytes_required": 123}


def test_after_provisioning_disk_block(evidence):
    r = evidence[0]
    r["observed_free_bytes"] = r["required_free_bytes"]
    r["prelaunch_free_bytes"] = r["required_free_bytes"] - 123
    assert verify(evidence)["full_install_pass"] is False


def test_valid_install(evidence):
    assert verify(successful(evidence))["full_install_pass"] is True


@pytest.mark.parametrize("field,value", [("manifest_sha256", "0" * 64), ("requirements_sha256", "0" * 64),
    ("verified_wheel_count", 226), ("gpu_qualified", True), ("approval", "APPROVED"),
    ("additional_free_bytes_required", 0), ("archive_bytes", 1), ("failed_wheels", ["bad"]),
    ("observed_free_bytes", 0)])
def test_invalid_preflight(evidence, field, value):
    evidence[0][field] = value
    with pytest.raises(ValueError): verify(evidence)


@pytest.mark.parametrize("field,value", [("installed_count", 226), ("origin_count", 226),
                                        ("pip_check", 1), ("phase", "PIP_CHECK")])
def test_invalid_install_receipt(evidence, field, value):
    successful(evidence)[0]["install_receipt"][field] = value
    with pytest.raises(ValueError): verify(evidence)


def test_extra_metadata_change_rejected(evidence):
    successful(evidence)[0]["actual_metadata"]["provides_extra"] = []
    with pytest.raises(ValueError): verify(evidence)


def test_extra_source_change_rejected(evidence):
    evidence[0]["source_overlay"]["modified_files"]["unexpected.py"] = {}
    with pytest.raises(ValueError): verify(evidence)


def test_falsified_disk_block_receipt(evidence):
    evidence[0]["install_receipt"] = {"phase": "METADATA_WRITTEN"}
    with pytest.raises(ValueError): verify(evidence)


def test_manifest_row_tampering(evidence):
    evidence[0]["wheel_manifest"]["artifacts"][0]["version"] = "99"
    with pytest.raises(ValueError): verify(evidence)
