# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Independently review Stage 1 reports; never create an install lock.

The expected ZIP digest and revision must be obtained through the owner's
authenticated GitHub artifact/run metadata, not from the ZIP itself.
No candidate code is imported, and no network or wheel installation occurs.
A passing report is consistency evidence, not package or release approval.
"""

import argparse
import hashlib
import json
import os
import platform
import re
import stat
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from urllib.parse import unquote

from packaging.requirements import Requirement
from packaging.utils import parse_wheel_filename
from packaging.version import Version

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2o_dependency_closure as closure
import r2o_dependency_inventory as inventory
import r2o_dependency_screen as screen
import r2o_research_archives as archives
import r2o_stage1_cpu as cpu
import r2o_stage1_followup as followup
import r2o_stage1_native as native
import r2o_stage1_research as stage1

require = stage1.require
MEMBERS = {
    "archive-verification.json", "torch_matched-acquisition.json",
    "historical_simulated_exception-acquisition.json",
    "setuptools-research.json", "stage1-remediation.json",
    "stage1-cpu.json", "stage1-followup.json",
}
LIMIT = 16 * 1024**2
SCOPES = ("torch_matched", "historical_simulated_exception")
SELECTOR_SHA = "d4bd632c4d6f5fda3179dc684e660516de7ecc71eb6b15e986f20e05084ead38"
REPLACEMENTS = {"setuptools", stage1.FFI, "rocm", stage1.EXT, "meteorjson"}
ERRORS = (ValueError, OSError, TypeError, KeyError, AttributeError,
          RuntimeError, zipfile.BadZipFile, OverflowError)


def read_reports(path, expected_sha, revision):
    require(closure.require_sha(expected_sha) and
            re.fullmatch(r"[0-9a-f]{40}", revision) is not None,
            "invalid expected evidence identity")
    require(path.is_file() and not path.is_symlink() and
            0 < path.stat().st_size <= 4 * LIMIT and archives.sha(path) == expected_sha,
            "research artifact digest or size mismatch")
    result = {}
    with zipfile.ZipFile(path) as z:
        members = z.infolist()
        require(len(members) == len(MEMBERS) and {m.filename for m in members} == MEMBERS
                and sum(m.file_size for m in members) <= 4 * LIMIT,
                "unexpected research artifact inventory")
        for member in members:
            mode = member.external_attr >> 16
            require(not member.is_dir() and stat.S_IFMT(mode) in (0, stat.S_IFREG)
                    and not (member.flag_bits & 1) and 0 < member.file_size <= LIMIT,
                    "invalid research artifact member")
            value = json.loads(z.read(member), object_pairs_hook=closure.lock.unique_object)
            require(isinstance(value, dict), "invalid research report")
            result[member.filename] = value
    for name in ("archive-verification.json", "stage1-cpu.json"):
        report = result[name]
        require(report["schema"] == 1 and report["revision"] == revision
                and report["approval"] == "NOT_APPROVED", "research report revision mismatch")
    require(result["stage1-followup.json"]["approval"] == "NOT_APPROVED",
            "unexpected followup approval state")
    return result


def check_frozen_evidence(reports, frozen_sha):
    a = reports["archive-verification.json"]
    c = reports["stage1-cpu.json"]
    require(a["source_closure_sha256"] == c["frozen_closure_sha256"] == frozen_sha
            and a["source_artifact_sha256"] == archives.INPUT_SHA
            and a["source_revision"] == archives.INPUT_REVISION,
            "frozen evidence identity mismatch")
    require(a["archive_count"] == a["bytes_verified"] ==
            a["metadata_sidecar_verified"] == 213 and a["wheel_policy_verified"] == 212,
            "frozen archive evidence incomplete")
    rejected = [r for r in a["results"] if r["status"] != "VERIFIED"]
    require(len(a["results"]) == 213 and len(rejected) == 1 and
            rejected[0]["name"] == stage1.EXT and
            rejected[0]["status"] == "WHEEL_POLICY_REJECTED",
            "unexpected historical wheel rejection")


def check_metadata_pair(report):
    require(report["status"] == "PAIRED_ACTUAL_METADATA_PASS_NOT_NATIVE_BUILD"
            and report["actual_metadata_equal"] is True
            and report["native_build_performed"] is False
            and closure.require_sha(report["source_snapshot_sha256"]),
            "actual metadata pair not verified")
    rows = report["results"]
    require(len(rows) == 2 and {r["setuptools_version"] for r in rows} == {"79.0.1", cpu.PATCHED},
            "unexpected metadata pair")
    for row in rows:
        m = row["metadata"]
        require(row["status"] == "ACTUAL_VLLM_METADATA_PASS_NOT_NATIVE_BUILD"
                and row["network_isolated"] is True and row["oci_image"] == cpu.BUILD_IMAGE
                and m["name"] == "vllm" and m["version"] == followup.METADATA_VERSION
                and m["backend_return_verified"] is True
                and closure.require_sha(m["raw_metadata_sha256"]),
                "unverified actual metadata result")
    require(all(rows[0]["metadata"][k] == rows[1]["metadata"][k] for k in archives.FIELDS),
            "actual metadata differs between setuptools arms")


def check_selector(report):
    require(report["status"] == "REPRODUCIBLE_RESEARCH_WHEEL_NOT_APPROVED"
            and report["independent_build_hashes_equal_and_metadata_compatible"] is True
            and len(report["builds"]) == 2, "selector pair not verified")
    for row in report["builds"]:
        require(row["status"] == "SELECTOR_RESEARCH_WHEEL_BUILT"
                and row["network_isolated"] is True and row["wheel_sha256"] == SELECTOR_SHA
                and row["filename"] == "rocm-10.1.0-py3-none-any.whl"
                and set(row["fixed_graph_metadata_checks"]) == set(SCOPES)
                and all(v is True for v in row["fixed_graph_metadata_checks"].values()),
                "selector identity or metadata differs")


def check_native(report):
    pair = report["native_compile"]
    require(pair["status"] == "PAIRED_NATIVE_WHEEL_REPRODUCED_NOT_APPROVED"
            and pair["reproducible"] is True and len(pair["builds"]) == 2
            and followup.native_reproducible(*pair["builds"]),
            "native pair not reproduced")
    candidate = pair["candidate"]
    manifest = report["native_build_inputs"]
    recipe = report["native_source_recipe"]
    digest = hashlib.sha256((json.dumps(manifest, sort_keys=True) + "\n").encode()).hexdigest()
    require(manifest["status"] == "NATIVE_BUILD_INPUT_IDENTITIES_RESEARCH_ONLY"
            and not manifest["unresolved"] and manifest["approval"] == "NOT_APPROVED"
            and pair["manifest_sha256"] == digest
            and recipe["status"] == "PREPARED_SOURCE_NOT_BUILT"
            and closure.require_sha(recipe["source_plan_sha256"]), "native input evidence mismatch")
    for build in pair["builds"]:
        require(build["network_isolated"] is True and build["oci_image"] == cpu.BUILD_IMAGE
                and build["candidate"] == candidate
                and build["toolchain"]["manifest_sha256"] == digest
                and build["toolchain"]["source_plan_sha256"] == recipe["source_plan_sha256"],
                "native pair provenance mismatch")
    require(candidate["name"] == stage1.EXT and candidate["version"] == native.VERSION
            and candidate["source_plan_matched"] is True and candidate["build_identity_matched"] is True
            and candidate["native_abi_qualified"] is False
            and candidate["native_links"]["record_verified"] is True
            and candidate["native_links"]["elf_count"] == 1
            and not candidate["native_links"]["cuda_needed"]
            and closure.require_sha(candidate["artifact_sha256"])
            and closure.require_sha(candidate["library_sha256"]),
            "unverified native candidate")


def check_native_cpu(report):
    pair = report["native_compile"]
    cpu_runtime = pair["cpu_runtime"]
    require(cpu_runtime["status"] == "NATIVE_CPU_RUNTIME_PASS_NOT_GPU_QUALIFICATION"
            and cpu_runtime["approval"] == "NOT_APPROVED"
            and cpu_runtime["checks_passed"] == followup.NATIVE_CPU_CHECKS
            and cpu_runtime["candidate_sha256"] == pair["candidate"]["artifact_sha256"]
            and cpu_runtime["network_isolated"] is True
            and cpu_runtime["oci_image"] == cpu.BUILD_IMAGE
            and cpu_runtime["exit"] == 0
            and cpu_runtime["jit_fallback_permitted"] is False
            and cpu_runtime["independent_runtime_environment"] is False
            and cpu_runtime["native_abi_qualified"] is False
            and cpu_runtime["gpu_qualified"] is False,
            "native CPU runtime evidence incomplete or not bound to derivative")


def check_json(report, source):
    m = report["meteorjson_cpu"]
    require(m["status"] == "JSON_CPU_BEHAVIOR_PASS_NOT_RELEASE_QUALIFICATION"
            and m["checks_passed"] == followup.JSON_CHECKS and m["input_count"] == 19
            and m["network_isolated"] is True and m["exit"] == 0
            and m["install_diagnostic"]["installed_identity_match"] is True,
            "JSON behaviour evidence incomplete")
    identities = {path: archives.sha(source / path) for path in followup.JSON_SOURCE.values()}
    require(m["actual_source_sha256"] == identities, "JSON source evidence differs")
    y = report["orjson_remediation"]["native_source_review"]
    lineage = y["yyjson_source_lineage"]
    require(y["crate_queries"] == y["completed"] == 28 and not y["matches"]
            and lineage["status"] == "EXACT_UPSTREAM_AND_DOWNSTREAM_LINEAGE_REVIEW_ONLY"
            and lineage["upstream_commit"] == followup.YYJSON_UPSTREAM_COMMIT
            and lineage["upstream_advisories"]["status"] == "QUERIED"
            and not lineage["upstream_advisories"]["advisory_ids"],
            "JSON native source advisory evidence incomplete")


def complete_rows(report, original, scope):
    """Do not accept a graph merely because unresolved is empty."""
    require(report["status"] == "ARTIFACT_IDENTITY_GRAPH_RESEARCH_ONLY"
            and report["approval"] == "NOT_APPROVED" and report["unresolved"] == []
            and report["known_security_blockers"] == []
            and report["metadata_comparator_pass"] is True
            and report["metadata_comparator_includes_unresolved_rows"] is False
            and report["current_json_root_compared"] is True
            and report["metadata_without_torch_triton_exception_pass"] is (scope == SCOPES[0])
            and report["simulated_torch_triton_exception"] is (scope != SCOPES[0]),
            "graph unresolved or metadata verification failed")
    rows = report["artifacts"]
    require(len(rows) == report["distribution_count"] == report["wheel_identity_count"] == len(original),
            "graph count mismatch")
    graph, filenames = {}, set()
    for row in rows:
        name, version = screen.identity(row)
        filename = row["file"]
        package, ver, _, _ = parse_wheel_filename(filename)
        require(row["research_status"] == "CANDIDATE_NOT_APPROVED"
                and package == name and ver == Version(version)
                and name not in graph and filename not in filenames
                and closure.require_sha(row["artifact_sha256"])
                and type(row["size"]) is int and 0 < row["size"] <= archives.MAX_UNPACKED,
                "invalid candidate wheel identity")
        if name in ("rocm", stage1.EXT):
            require("url" not in row, "source-derived artifact has publisher URL")
        else:
            url = inventory.validated_url(row["url"], screen.SOURCE_HOSTS)
            require(unquote(url.path.rsplit("/", 1)[-1]) == filename,
                    "candidate publisher URL/file mismatch")
        graph[name] = {k: v for k, v in row.items() if k != "research_status"}
        filenames.add(filename)
    require(set(graph) == (set(original) - {"orjson"}) | {"meteorjson"}
            and not (set(graph) & closure.lock.FORBIDDEN), "candidate graph membership differs")
    for name in set(graph) - REPLACEMENTS:
        require(graph[name] == original[name], "unexpected frozen dependency change")
    return graph


def check_graphs(report, frozen, source, env):
    require(set(report["closures"]) == set(SCOPES), "unexpected compiler arms")
    result = {}
    for scope in SCOPES:
        current = report["closures"][scope]
        graph = complete_rows(current, frozen[scope], scope)
        for name, version, digest in (
            ("setuptools", cpu.PATCHED, cpu.PATCHED_SHA),
            (stage1.FFI, native.FFI, native.FFI_SHA),
            ("meteorjson", followup.METEOR_VERSION, followup.METEOR_SHA),
            ("rocm", "10.1.0", SELECTOR_SHA),
        ):
            require(graph[name]["version"] == version and graph[name]["artifact_sha256"] == digest,
                    "replacement identity differs from reviewed candidate")
        n = report["native_compile"]["candidate"]
        ext = graph[stage1.EXT]
        require(all(ext[k] == n[k] for k in ("version", "file", "size", "artifact_sha256"))
                and all(ext[k] == n["metadata"][k] for k in archives.FIELDS),
                "native candidate graph identity differs")
        compiler = closure.MATCHED if scope == SCOPES[0] else closure.HISTORICAL
        roots = followup.patched_roots(closure.root_requirements(source, compiler), env)
        roots.append(Requirement(stage1.EXT + "==" + native.VERSION))
        require(current["research_root_requirements"] == [str(r) for r in roots]
                and stage1.graph_check(graph, roots, scope)
                and stage1.graph_check(graph, roots, SCOPES[0]) is (scope == SCOPES[0]),
                "independent dependency walk failed")
        result[scope] = graph
    a, b = (result[scope] for scope in SCOPES)
    require([name for name in sorted(a) if a[name] != b[name]] == ["triton"],
            "compiler-only comparison differs")
    return result


def check_actual_metadata_edges(metadata, graph, env):
    """Validate the real vLLM output, not only the simulated source roots.

    The current source has exactly two active setuptools caps and the
    old FFI pin in its runtime metadata. Report them explicitly rather
    than assuming a metadata-generation pass permits the new versions.
    Optional vLLM extras are outside this default-serving comparison.
    """
    from collections import Counter

    blockers = Counter()
    for req in closure.active_requirements(metadata["requires_dist"], [], env):
        name, extras = closure.identifier(req)
        require(name in graph and set(extras) <= set(graph[name]["provides_extra"])
                and set(extras) <= set(graph[name]["selected_extras"]),
                "actual metadata dependency or extra absent from graph")
        version = graph[name]["version"]
        if not req.specifier.contains(version, prereleases=True):
            blockers[(name, str(req.specifier), version)] += 1
    expected = Counter({
        ("setuptools", "<80.0.0,>=78.1.1", cpu.PATCHED): 1,
        ("setuptools", "<81.0.0,>=78.1.1", cpu.PATCHED): 1,
        (stage1.FFI, "==0.1.11", native.FFI): 1,
    })
    require(blockers == expected, "unexpected actual metadata conflict")
    return {"status": "EXACT_RUNTIME_PIN_MIGRATIONS_REQUIRED",
            "current_metadata_compatible": False,
            "default_runtime_edges_checked": True, "optional_extras_qualified": False,
            "conflicts": [{"name": name, "requirement": spec, "candidate_version": version,
                           "occurrences": count}
                          for (name, spec, version), count in sorted(blockers.items())]}


def check_advisories(report, graphs, frozen):
    # A private local derivative is never sent to a public service. The
    # upstream extension version remains an explicitly limited comparator.
    public = {scope: {**graph, stage1.EXT: frozen[scope][stage1.EXT]}
              for scope, graph in graphs.items()}
    expected = screen.query_inventory({"packages": []}, {"packages": []}, public)
    rows = report["advisories"]
    seen = set()
    for row in rows:
        key = (row["name"], row["query_version"])
        require(key not in seen and key in expected and
                row["observations"] == expected[key] and row["status"] == "QUERIED"
                and row["advisory_ids"] == [], "advisory coverage or finding requires review")
        seen.add(key)
    require(seen == set(expected), "missing advisory identities")
    require(report["advisory_summary"]["queries"] == report["advisory_summary"]["completed"] ==
            len(expected) and report["advisory_summary"]["matches"] == [],
            "advisory summary differs")


def evaluate(reports, frozen, frozen_sha, source, env):
    f = reports["stage1-followup.json"]
    c = reports["stage1-cpu.json"]
    gates = {}

    def gate(name, fn):
        try:
            result = fn()
        except ERRORS:
            gates[name] = "BLOCKED"
            return None
        gates[name] = "CONSISTENT"
        return result

    gate("frozen_evidence", lambda: check_frozen_evidence(reports, frozen_sha))
    gate("setuptools_metadata_pair", lambda: check_metadata_pair(f["actual_vllm_metadata"]))
    gate("selector_pair", lambda: check_selector(c["selector_build"]))
    gate("native_pair", lambda: check_native(f))
    gate("native_cpu_runtime", lambda: check_native_cpu(f))
    gate("json_behavior_and_source", lambda: check_json(f, source))
    graphs = gate("independent_graph_walk", lambda: check_graphs(f, frozen, source, env))
    migrations = None
    if graphs is None:
        gates["advisory_inventory"] = "BLOCKED"
        gates["actual_metadata_edges"] = "BLOCKED"
    else:
        gate("advisory_inventory", lambda: check_advisories(f, graphs, frozen))
        if gates["setuptools_metadata_pair"] == "CONSISTENT":
            migrations = gate("actual_metadata_edges", lambda: check_actual_metadata_edges(
                f["actual_vllm_metadata"]["results"][0]["metadata"], graphs[SCOPES[0]], env))
        else:
            gates["actual_metadata_edges"] = "BLOCKED"
    candidate_review = {"status": "NOT_RUN_IN_HISTORICAL_REPORT", "full_install_pass": False}
    if "candidate_install" in f:
        def review_candidate():
            from r2o_stage1_candidate import SOURCE_EDITS, overlay_file
            from r2o_stage1_candidate_receipt import check_candidate_install

            require(graphs is not None and gates["setuptools_metadata_pair"] == "CONSISTENT",
                    "candidate graph or metadata baseline not verified")
            edits = {}
            for path in SOURCE_EDITS:
                raw = (source / path).read_bytes()
                edits[path] = {"before_sha256": hashlib.sha256(raw).hexdigest(),
                               "after_sha256": hashlib.sha256(overlay_file(path, raw)).hexdigest()}
            return check_candidate_install(f["candidate_install"], graphs[SCOPES[0]],
                                           f["actual_vllm_metadata"], c["revision"], edits,
                                           cpu.BUILD_IMAGE)

        candidate_review = gate("candidate_install_receipt", review_candidate) or {
            "status": "CANDIDATE_INSTALL_RECEIPT_BLOCKED", "full_install_pass": False}
    passed = all(v == "CONSISTENT" for v in gates.values())
    return {"schema": 1, "status": "STAGE1_REPORT_CONSISTENCY_PASS_NOT_APPROVED" if passed
            else "STAGE1_REPORT_CONSISTENCY_BLOCKED", "approval": "NOT_APPROVED",
            "gates": gates, "required_runtime_pin_migrations": migrations,
            "candidate_install_evidence": candidate_review,
            "wheel_bytes_reverified": False,
            "production_lock_created": False, "production_pins_changed": False,
            "native_abi_qualified": False, "gpu_qualified": False,
            "deployment_security_qualified": False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("artifact", "frozen-input", "source", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--artifact-sha256", required=True)
    p.add_argument("--revision", required=True)
    args = p.parse_args()
    os.umask(0o077)
    require(sys.platform == "linux" and sys.version_info[:2] == (3, 12)
            and platform.machine() == "x86_64", "review requires target marker environment")
    require(subprocess.check_output(["git", "-C", str(args.source), "rev-parse", "HEAD"],
                                    text=True).strip() == args.revision,
            "source revision mismatch")
    subprocess.run(["git", "-C", str(args.source), "diff", "--quiet", "HEAD", "--"],
                   check=True, timeout=30)
    reports = read_reports(args.artifact, args.artifact_sha256, args.revision)
    with tempfile.TemporaryDirectory(prefix="r2o-stage1-evidence-") as temp:
        data, graphs, digest = archives.frozen_graphs(args.frozen_input, Path(temp))
        result = evaluate(reports, graphs, digest, args.source, data["target_marker_environment"])
    result.update(revision=args.revision, artifact_sha256=args.artifact_sha256,
                  frozen_closure_sha256=digest)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "STAGE1_REPORT_CONSISTENCY_PASS_NOT_APPROVED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
