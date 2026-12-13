# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Independent consistency checks for the Stage 1 full-install report.

Consume the already reconstructed and verified research graph; never install,
execute candidate code, produce a lock, or approve a release.
"""
import hashlib
import json
import re
from urllib.parse import quote

GIB = 1024**3
PASS = "CANDIDATE_FULL_OFFLINE_INSTALL_AND_METADATA_PASS_NOT_APPROVED"
DISK = "CANDIDATE_INSTALL_DISK_BLOCKED"
FLAGS = ("production_lock_created", "production_pins_changed", "native_abi_qualified",
         "gpu_qualified", "full_vllm_native_build_performed", "optional_extras_qualified",
         "historical_compiler_install_attempted")
FIELDS = ("name", "version", "file", "size", "artifact_sha256", "selected_extras")
MIGRATIONS = {("setuptools", "<80.0.0,>=78.1.1"),
              ("setuptools", "<81.0.0,>=78.1.1"),
              ("apache-tvm-ffi", "==0.1.11")}
OVERLAY_PATHS = {"requirements/common.txt", "requirements/rocm.txt", "pyproject.toml"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def is_sha(s):
    return isinstance(s, str) and re.fullmatch(r"[0-9a-f]{64}", s) is not None


def encoded_json(data):
    return (json.dumps(data, sort_keys=True) + "\n").encode()


def integer(value):
    require(type(value) is int and value >= 0, "invalid numeric receipt")
    return value


def candidate_manifest(graph):
    require(len(graph) == 227, "unexpected candidate graph size")
    rows = []
    files = set()
    for name, row in sorted(graph.items()):
        require(row["name"] == name and is_sha(row["artifact_sha256"])
                and integer(row["size"]) > 0 and row["file"] not in files,
                "invalid graph identity")
        files.add(row["file"])
        rows.append({key: row[key] for key in FIELDS})
    return {"schema": 1, "kind": "candidate_acquisition_manifest_not_install_lock",
            "approval": "NOT_APPROVED", "compiler_arm": "torch_matched",
            "torch_triton_exception_permitted": False, "artifacts": rows}


def requirement_bytes(rows):
    lines = []
    for row in rows:
        extras = "[" + ",".join(row["selected_extras"]) + "]" if row["selected_extras"] else ""
        lines.append(row["name"] + extras + " @ file:///inputs/wheels/"
                     + quote(row["file"], safe="") + " --hash=sha256:" + row["artifact_sha256"])
    return ("\n".join(lines) + "\n").encode()


def check_metadata(actual, baseline, graph):
    changes, expected = set(), []
    for row in baseline["requires_dist"]:
        key = (row["name"], row["specifier"])
        if key in MIGRATIONS:
            require(key not in changes, "ambiguous baseline metadata migration")
            changes.add(key)
            row = {**row, "specifier": "==" + graph[key[0]]["version"]}
        expected.append(row)
    require(changes == MIGRATIONS, "baseline metadata migration incomplete")
    require(actual["name"] == baseline["name"] == "vllm"
            and actual["version"] == baseline["version"]
            and actual["backend_return_verified"] is True
            and is_sha(actual["raw_metadata_sha256"])
            and actual["requires_dist"] == sorted(expected, key=lambda row: json.dumps(row, sort_keys=True))
            and actual["provides_extra"] == baseline["provides_extra"]
            and actual["requires_python"] == baseline["requires_python"],
            "actual installed metadata differs beyond reviewed migrations")


def check_candidate_install(report, graph, baseline, revision, expected_overlay, image):
    """Distinguish consistent disk-blocked evidence from a full install pass."""
    require(report["status"] in (PASS, DISK), "candidate did not reach the full installation preflight")
    require(report["approval"] == "NOT_APPROVED" and all(report[k] is False for k in FLAGS),
            "unexpected qualification claims")
    manifest = candidate_manifest(graph)
    rows = manifest["artifacts"]
    require(report["wheel_manifest"] == manifest
            and report["manifest_sha256"] == sha(encoded_json(manifest))
            and report["requirements_sha256"] == sha(requirement_bytes(rows))
            and integer(report["artifact_count"]) == integer(report["verified_wheel_count"]) == len(rows)
            and report["failed_wheels"] == [] and report["archive_bytes"] == sum(r["size"] for r in rows),
            "candidate wheelhouse evidence differs from reconstructed graph")
    overlay = report["source_overlay"]
    require(overlay["base_revision"] == revision
            and overlay["base_snapshot_sha256"] == baseline["source_snapshot_sha256"]
            and is_sha(overlay["candidate_snapshot_sha256"])
            and overlay["candidate_snapshot_sha256"] != overlay["base_snapshot_sha256"]
            and overlay["tracked_source_changed"] is False
            and overlay["scope"] == "private_rocm_research_only"
            and set(expected_overlay) == OVERLAY_PATHS and overlay["modified_files"] == expected_overlay,
            "candidate source overlay differs")
    policy = {name: graph[name]["version"] for name in
              ("setuptools", "apache-tvm-ffi", "triton", "torch-c-dlpack-ext", "meteorjson")}
    policy.update(historical_torch_triton_exception="NOT_PERMITTED", production_policy_applied=False)
    require(overlay["planned_installer_policy"] == policy, "candidate installer policy differs")
    expanded = integer(report["expanded_bytes"])
    largest = integer(report["largest_wheel_expanded_bytes"])
    sdk = integer(report["sdk_nested_expansion_bytes"])
    required = integer(report["required_free_bytes"])
    observed = integer(report["observed_free_bytes"])
    effective = integer(report.get("prelaunch_free_bytes", observed))
    require(0 < largest <= expanded <= 24 * GIB and sdk <= 8 * GIB
            and 0 < required - expanded - max(largest, sdk) - GIB <= 384 * 1024**2
            and integer(report["additional_free_bytes_required"]) == max(0, required - effective),
            "candidate storage receipt is inconsistent")
    if report["status"] == DISK:
        require(effective < required and not report.get("install_receipt")
                and "actual_metadata" not in report, "disk-blocked report claims installation")
        return {"status": "DISK_BLOCKED_CONSISTENT_NOT_APPROVED", "full_install_pass": False,
                "additional_free_bytes_required": required - effective}
    receipt = report["install_receipt"]
    require("prelaunch_free_bytes" in report and effective >= required and observed >= required
            and report["network_isolated"] is True and report["oci_image"] == image
            and report["sandbox"] == "restricted_oci" and type(report["exit"]) is int and report["exit"] == 0
            and receipt["phase"] == "METADATA_WRITTEN"
            and integer(receipt["installed_count"]) == integer(receipt["origin_count"]) == len(rows)
            and receipt["pip_check"] is True and "guest_exit" not in receipt and "diagnostic" not in receipt
            and report["actual_metadata_matches_reviewed_overlay"] is True,
            "candidate installation receipt is incomplete")
    check_metadata(report["actual_metadata"], baseline["results"][0]["metadata"], graph)
    return {"status": "FULL_INSTALL_RECEIPT_CONSISTENT_NOT_APPROVED", "full_install_pass": True,
            "verified_wheel_count": len(rows)}
