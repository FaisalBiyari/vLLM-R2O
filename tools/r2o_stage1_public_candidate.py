# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the exact Stage 1 CPU research using only the public baseline.

No private artifact input, deployment lock, production pin changes or GPU
qualification. Raw research objects stay in memory or disposable scratch;
only explicitly typed, bounded status evidence leaves this driver.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

GIB = 1024**3
PASS = "PUBLIC_CANDIDATE_INSTALL_CONSISTENT_NOT_APPROVED"
BLOCKED = "PUBLIC_CANDIDATE_REVIEW_REQUIRED"
CANDIDATE_PASS = "CANDIDATE_FULL_OFFLINE_INSTALL_AND_METADATA_PASS_NOT_APPROVED"
DISK = "CANDIDATE_INSTALL_DISK_BLOCKED"
CANDIDATE_STATUSES = {CANDIDATE_PASS, DISK, "CANDIDATE_ACQUISITION_DISK_BLOCKED",
                      "CANDIDATE_WHEELHOUSE_REVIEW_REQUIRED", "CANDIDATE_INSTALL_REVIEW_REQUIRED",
                      "CANDIDATE_OFFLINE_INSTALL_OR_METADATA_REVIEW_REQUIRED",
                      "BLOCKED_PRIOR_RESEARCH_EVIDENCE_REQUIRED"}
RECEIPT_PHASES = {"CREATE_VENV", "INSTALL_EXACT_WHEELHOUSE", "VERIFY_INSTALLED_IDENTITIES",
                  "VERIFY_INSTALLED_ORIGINS", "PIP_CHECK", "ACTUAL_MIGRATED_METADATA", "METADATA_WRITTEN"}
DIAGNOSTICS = {"DISK_SPACE", "HASH", "RESOLUTION", "MISSING_WHEEL", "INVALID_WHEEL",
               "PYTHON_VERSION", "DEPENDENCY_CONFLICT"}
STORAGE_FIELDS = ("initial_free_bytes", "archive_bytes", "expanded_bytes", "largest_wheel_expanded_bytes",
                  "sdk_nested_expansion_bytes", "required_free_bytes", "observed_free_bytes",
                  "prelaunch_free_bytes", "additional_free_bytes_required")
GATES = ("selector_pair", "native_pair", "native_cpu_runtime", "json_behavior_and_source",
         "independent_graph_walk", "advisory_inventory", "setuptools_metadata_pair",
         "actual_metadata_edges", "candidate_install_receipt", "candidate_source_snapshot")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def bounded(value, upper):
    return type(value) is int and 0 <= value <= upper


def valid_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def candidate_summary(report):
    """Never copy arbitrary diagnostic strings, metadata, paths or manifests."""
    if not isinstance(report, dict):
        return {"status": "UNCLASSIFIED"}
    status = report.get("status")
    out = {"status": status if isinstance(status, str) and status in CANDIDATE_STATUSES else "UNCLASSIFIED"}
    for key in STORAGE_FIELDS:
        value = report.get(key)
        if bounded(value, 1024 * GIB):
            out[key] = value
    for key in ("artifact_count", "verified_wheel_count"):
        if bounded(report.get(key), 227):
            out[key] = report[key]
    for key in ("manifest_sha256", "requirements_sha256"):
        if valid_sha(report.get(key)):
            out[key] = report[key]
    r = report.get("install_receipt")
    if isinstance(r, dict):
        safe = {}
        phase = r.get("phase")
        if isinstance(phase, str) and phase in RECEIPT_PHASES:
            safe["phase"] = phase
        for key in ("installed_count", "origin_count"):
            if bounded(r.get(key), 227):
                safe[key] = r[key]
        if type(r.get("pip_check")) is bool:
            safe["pip_check"] = r["pip_check"]
        if bounded(r.get("guest_exit"), 255):
            safe["guest_exit"] = r["guest_exit"]
        values = r.get("diagnostic")
        if isinstance(values, list) and len(values) <= len(DIAGNOSTICS) and all(
                isinstance(v, str) and v in DIAGNOSTICS for v in values):
            safe["diagnostic"] = sorted(set(values))
        out["install_receipt"] = safe
    return out


def source_check(source, revision):
    require(subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"],
                                    text=True, timeout=30).strip() == revision, "source revision mismatch")
    subprocess.run(["git", "-C", str(source), "diff", "--quiet", "HEAD", "--"],
                   check=True, timeout=30, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def execute(source, revision, work, summary):
    from packaging.tags import sys_tags
    import r2o_dependency_closure as closure
    import r2o_stage1_public_input as public
    import r2o_stage1_cpu as cpu
    import r2o_stage1_followup as followup
    import r2o_stage1_evidence as evidence
    import r2o_stage1_candidate as candidate
    import r2o_stage1_candidate_receipt as receipt

    def gate(name, fn):
        require(name in GATES, "unexpected evidence gate")
        summary["phase"] = name
        result = fn()
        summary["gates"][name] = "CONSISTENT"
        return result

    summary["phase"] = "PUBLIC_BASELINE"
    baseline_progress = {}
    pins = public.load_pins(source / "tools/r2o_stage1_public_pins.txt")
    graphs, env = public.reconstruct(pins, source, revision, work, baseline_progress)
    summary["baseline_graph_sha256"] = public.verify_graphs(graphs, pins)
    summary["baseline_count"] = len(graphs["torch_matched"])
    summary["historical_orjson_metadata_only"] = True
    summary["phase"] = "SELECTOR_PAIR"
    retained = work / "retained-selector"
    selector = cpu.selector_research(graphs, source, closure.Catalog(work, env, list(sys_tags())),
                                     env, work, retain=retained)
    gate("selector_pair", lambda: evidence.check_selector(selector))
    selector_path = retained / "rocm-10.1.0-py3-none-any.whl"
    require(selector_path.is_file() and not selector_path.is_symlink() and
            followup.archives.sha(selector_path) == evidence.SELECTOR_SHA, "selector retention mismatch")
    summary["selector_sha256"] = evidence.SELECTOR_SHA
    summary["phase"] = "FOLLOWUP"
    f = followup.run_followup(graphs, source, revision, closure.Catalog(work, env, list(sys_tags())),
                             env, work, selector_path)
    summary["candidate_install"] = candidate_summary(f.get("candidate_install"))
    gate("native_pair", lambda: evidence.check_native(f))
    gate("native_cpu_runtime", lambda: evidence.check_native_cpu(f))
    gate("json_behavior_and_source", lambda: evidence.check_json(f, source))
    remediated = gate("independent_graph_walk", lambda: evidence.check_graphs(f, graphs, source, env))
    gate("advisory_inventory", lambda: evidence.check_advisories(f, remediated, graphs))
    gate("setuptools_metadata_pair", lambda: evidence.check_metadata_pair(f["actual_vllm_metadata"]))
    matched = remediated["torch_matched"]
    require("orjson" not in matched and len(matched) == 227, "historical comparator entered runtime graph")
    gate("actual_metadata_edges", lambda: evidence.check_actual_metadata_edges(
        f["actual_vllm_metadata"]["results"][0]["metadata"], matched, env))
    result = f["candidate_install"]
    changes = {}
    for path in candidate.SOURCE_EDITS:
        raw = (source / path).read_bytes()
        changes[path] = {"before_sha256": hashlib.sha256(raw).hexdigest(),
                         "after_sha256": hashlib.sha256(candidate.overlay_file(path, raw)).hexdigest()}
    checked = gate("candidate_install_receipt", lambda: receipt.check_candidate_install(
        result, matched, f["actual_vllm_metadata"], revision, changes, cpu.BUILD_IMAGE))
    # Recreate the exact candidate overlay independently after the guest exits.
    def verify_snapshot():
        with tempfile.TemporaryDirectory(prefix="verify-overlay-", dir=work) as tmp:
            root = Path(tmp)
            observed = candidate.candidate_snapshot(source, revision, root)
            require(all(result["source_overlay"][k] == v for k, v in observed.items()) and
                    result["build_system_requirements"] == candidate.check_build_system(
                        root / "source.tar", matched, env), "independent candidate overlay mismatch")
            size = (root / "source.tar").stat().st_size
            require(result["required_free_bytes"] == result["expanded_bytes"] + max(
                result["largest_wheel_expanded_bytes"], result["sdk_nested_expansion_bytes"]) + size + GIB,
                "independent exact storage budget differs")
    gate("candidate_source_snapshot", verify_snapshot)
    source_check(source, revision)
    summary["phase"] = "FINISHED"
    if checked["full_install_pass"] is True and all(summary["gates"][k] == "CONSISTENT" for k in GATES):
        summary["status"] = PASS
        summary["full_install_pass"] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    require(os.getuid() != 0 and re.fullmatch(r"[0-9a-f]{40}", args.revision), "invalid invocation")
    summary = {"schema": 1, "revision": args.revision, "approval": "NOT_APPROVED", "status": BLOCKED,
               "phase": "SOURCE_VERIFICATION", "gates": dict.fromkeys(GATES, "NOT_RUN"),
               "private_artifact_ingested": False, "production_lock_created": False,
               "production_pins_changed": False, "gpu_qualified": False, "native_abi_qualified": False,
               "full_vllm_native_build_performed": False, "full_install_pass": False}
    try:
        source_check(args.source, args.revision)
        with tempfile.TemporaryDirectory(prefix="r2o-public-candidate-") as tmp:
            work = Path(tmp)
            summary["scratch_initial_free_bytes"] = shutil.disk_usage(work).free
            execute(args.source, args.revision, work, summary)
    except Exception:
        # Raw diagnostics are intentionally not serialized or logged publicly.
        phase = summary["phase"]
        if phase in summary["gates"] and summary["gates"][phase] == "NOT_RUN":
            summary["gates"][phase] = "BLOCKED"
        summary["status"] = BLOCKED
        summary["full_install_pass"] = False
    with args.output.open("x") as stream:
        json.dump(summary, stream, sort_keys=True, indent=2)
        stream.write("\n")
    return 0 if summary["status"] == PASS else 1


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    raise SystemExit(main())
