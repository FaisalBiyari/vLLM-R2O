# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check private candidate evidence completeness, not authenticity or publication approval."""

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r2o_ci_policy import (  # noqa: E402
    PROFILES, require, validate_junit, validate_subtest_audit,
)

BASE = "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"
SCOPES = ("v620", "w6800x-duo", "alu", "gfx1030-qr", "gfx942-qr",
          "gfx950-qr", "gptq-graph", "mtp2", "long-240k")
COMMON = ("owner-settings", "hosted-cpu-artifact", "independent-port",
          "full-history-privacy", "source-licenses", "dependency-lock",
          "core-clean-install", "independent-build", "binary-abi-sbom",
          "candidate-asset-review")
THROUGHPUT = ("prefill_tok_s", "decode_tok_s", "throughput_tok_s")
LATENCY = ("ttft_p50_ms", "ttft_p95_ms", "itl_p95_ms", "e2e_p95_ms")
METRICS = THROUGHPUT + LATENCY + ("peak_vram_bytes",)


def hexid(value, length):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{%d}" % length, value) is not None


def matrix(scopes):
    require(len(scopes) == len(set(scopes)) and set(scopes) <= set(SCOPES),
            "unknown or duplicate qualification scope")
    rows = {name: {} for name in COMMON}

    def profile(key, name, arch, devices, tp=None):
        rows[key] = {"profile": name, "arch": arch, "devices": devices}
        if tp is not None:
            rows[key]["tp"] = tp

    def hardware(label, arch, groups):
        rows[label + "-inventory"] = {}
        profile(label + "-runtime", "runtime-policy", arch, 2)
        profile(label + "-model-tp1", "architecture-model", arch, 1, 1)
        profile(label + "-model-tp2", "architecture-model", arch, 2, 2)
        rows[label + "-serving-numerics"] = {}
        rows[label + "-performance"] = {"benchmark_tps": groups, "arch": arch}

    rdna = ["w6800x"] + [s for s in ("v620", "w6800x-duo") if s in scopes]
    for label in rdna:
        hardware(label, "gfx1030", [1, 2, 4])
        profile(label + "-core", "gfx1030-core", "gfx1030", 2)
        profile(label + "-triton", "gfx1030-triton", "gfx1030", 2)
        if "alu" in scopes:
            profile(label + "-alu", "gfx1030-alu", "gfx1030", 2)
            rows[label + "-alu-fallback"] = {}
        if "gptq-graph" in scopes:
            rows[label + "-gptq-graph"] = {}
        if "mtp2" in scopes:
            rows[label + "-mtp2"] = {"benchmark_tps": [4], "arch": "gfx1030"}
        if "long-240k" in scopes:
            rows[label + "-240k"] = {}
    if "alu" in scopes:
        rows["alu-build-abi-license"] = {}
    # A QR claim is deliberately limited to the named W6800X qualified cliques.
    # V620/Duo transport claims require separate explicitly reviewed coverage.
    if "gfx1030-qr" in scopes:
        rows["gfx1030-qr-build-abi"] = {}
        for tp in (2, 4):
            profile("w6800x-qr-tp" + str(tp), "gfx1030-qr", "gfx1030", tp, tp)
            rows["w6800x-peer-tp" + str(tp)] = {}
    rows["mi250-build-abi"] = {}
    hardware("mi250", "gfx90a", [1, 2, 4, 8])
    for arch in ("gfx942", "gfx950"):
        if arch + "-qr" in scopes:
            rows[arch + "-build-abi"] = {}
            hardware(arch, arch, [1, 2])
            rows[arch + "-peer-tp2"] = {}
            profile(arch + "-qr-tp2", "cdna-qr", arch, 2, 2)
    return rows


def read_json(path):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, "duplicate JSON key")
            result[key] = value
        return result

    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 32 * 1024 * 1024,
            "missing, symlinked or oversized JSON")
    return json.loads(path.read_text(), object_pairs_hook=pairs,
                      parse_constant=lambda value: require(False, "nonfinite JSON number"))


def check_profile(report, row, revision, tree):
    require(report["revision"] == revision and report["tree"] == tree
            and report["status"] == "PASS" and report["profile"] == row["profile"],
            "profile identity or verdict mismatch")
    runtime = report["runtime"]
    require(runtime["source_commit"] == revision and runtime["source_tree"] == tree
            and runtime["architecture"] == row["arch"]
            and runtime["devices"] == [row["arch"]] * row["devices"],
            "runtime architecture/count/source mismatch")
    require(all(hexid(runtime.get(key), 64) for key in ("wheel_sha256", "lock_sha256",
            "abi_record_sha256", "native_sha256", "installed_package_sha256"))
            and isinstance(runtime.get("version"), str) and runtime["version"]
            and (runtime.get("companion_sha256") == "none"
                 or hexid(runtime.get("companion_sha256"), 64)),
            "runtime artifact identities absent")
    if row["profile"] == "gfx1030-alu":
        require(hexid(runtime.get("companion_sha256"), 64), "ALU artifact identity absent")
    if "tp" in row:
        require(type(runtime.get("tp")) is int and runtime["tp"] == row["tp"],
                "runtime TP mismatch")
    if row["profile"] == "gfx1030-qr":
        require(hexid(runtime.get("qr_sha256"), 64), "QR binary identity absent")
    suites = report["suites"]
    expected = PROFILES[row["profile"]]
    require(len(suites) == len(expected), "incomplete profile suites")
    for result, (name, files, selection) in zip(suites, expected):
        require(result["suite"] == name and result["files"] == list(files)
                and result["selection"] == selection, "profile suite selection mismatch")
        p, s, n, sub = (result[k] for k in ("passed", "expected_skips", "selected", "passed_subtests"))
        require(all(type(v) is int and v >= 0 for v in (p, s, n, sub))
                and p > 0 and p + s == n, "invalid suite counts")
        require(s == 0 or (s == 1 and name == "attention-alu"
                           and row["profile"] == "gfx1030-alu"), "unexpected skip")


def benchmark_cases(tps):
    return {f"tp{tp}-{length}-{load}" for tp in tps
            for length in ("short", "long") for load in ("single", "load")}


def check_benchmarks(report, row, revision, tree, gate):
    require(report["revision"] == revision and report["tree"] == tree
            and report["gate"] == gate, "benchmark identity mismatch")
    require(all(hexid(report.get(key), 64) for key in ("candidate_wheel_sha256",
                "candidate_lock_sha256", "candidate_native_sha256")),
            "benchmark candidate artifact identities missing")
    kind = report["baseline_kind"]
    require(kind in ("stock-upstream", "same-source-disabled")
            and report["baseline_revision"] == (BASE if kind == "stock-upstream" else revision),
            "unreviewed baseline revision")
    require(set(report["cases"]) == benchmark_cases(row["benchmark_tps"]),
            "missing or unexpected benchmark cases")
    for case_id, case in report["cases"].items():
        require(all(hexid(case.get(k), 64) for k in
                    ("workload_sha256", "baseline_config_sha256", "candidate_config_sha256"))
                and case["baseline_config_sha256"] != case["candidate_config_sha256"],
                "missing workload or distinct configuration identities")
        parts = case_id.split("-")
        require(type(case["prompt_tokens"]) is int
                and (case["prompt_tokens"] == 1024 if parts[1] == "short"
                     else case["prompt_tokens"] >= 16384)
                and type(case["output_tokens"]) is int and case["output_tokens"] == 512
                and type(case["concurrency"]) is int
                and case["concurrency"] == (1 if parts[2] == "single" else 4),
                "benchmark workload differs from matrix")
        left, right = case["baseline"], case["candidate"]
        require(isinstance(left, list) and isinstance(right, list)
                and len(left) == len(right) >= 5, "five or more paired repetitions required")
        for a, b in zip(left, right):
            for run in (a, b):
                require(type(run["errors"]) is int and run["errors"] == 0
                        and type(run["requests"]) is int
                        and run["requests"] >= case["concurrency"]
                        and type(run["completed"]) is int
                        and run["completed"] == run["requests"]
                        and type(run["generated_tokens"]) is int
                        and run["generated_tokens"] == run["requests"] * case["output_tokens"],
                        "failed or incomplete benchmark requests")
                require(all(type(run[m]) in (int, float) and 0 < run[m] < float("inf")
                            and math.isfinite(run[m]) for m in METRICS),
                        "nonpositive or nonfinite benchmark metric")
                require(run["ttft_p95_ms"] >= run["ttft_p50_ms"], "invalid TTFT percentiles")
            require(a["requests"] == b["requests"], "paired request counts differ")
        for metric in METRICS:
            a = statistics.median(run[metric] for run in left)
            b = statistics.median(run[metric] for run in right)
            if metric in THROUGHPUT:
                require(b >= 0.95 * a, f"{case_id}: {metric} regressed over 5%")
            else:
                require(b <= 1.10 * a, f"{case_id}: {metric} regressed over 10%")


def check_bundle(index, root, revision, tree, scopes):
    require(hexid(revision, 40) and hexid(tree, 40), "invalid expected source identity")
    require(type(index["schema"]) is int and index["schema"] == 1
            and index["revision"] == revision and index["tree"] == tree
            and isinstance(index["scope"], list) and sorted(index["scope"]) == sorted(scopes),
            "candidate or approved scope mismatch")
    expected = matrix(scopes)
    require(set(index["gates"]) == set(expected), "missing or unexpected qualification gates")
    used = set()
    for gate, row in expected.items():
        entry = index["gates"][gate]
        require(entry["status"] == "PASS", f"{gate}: failed or not run")
        files = entry["evidence"]
        require(isinstance(files, list) and bool(files), f"{gate}: missing evidence")
        paths = []
        for file in files:
            name, sha = file["file"], file["sha256"]
            # A flat private evidence directory avoids path traversal and directory symlinks.
            require(isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,199}", name)
                    and name not in used and hexid(sha, 64), "invalid or reused evidence identity")
            path = root / name
            require(path.is_file() and not path.is_symlink() and path.stat().st_size > 0,
                    "evidence missing, empty or symlinked")
            with path.open("rb") as stream:
                require(hashlib.file_digest(stream, "sha256").hexdigest() == sha,
                        f"{gate}: evidence hash mismatch")
            used.add(name)
            paths.append(path)
        # For a profile, require its raw XML and independent hook audit in
        # suite order, as well as the summary. Never rely on counts alone.
        if "profile" in row:
            report = read_json(paths[0])
            check_profile(report, row, revision, tree)
            suites = report["suites"]
            require(len(paths) >= 1 + 2 * len(suites), "profile JUnit/hook evidence missing")
            for i, suite in enumerate(suites):
                xml, audit_path = paths[1 + 2 * i:3 + 2 * i]
                audit = validate_subtest_audit(audit_path)
                actual = validate_junit(xml, row["profile"], suite["suite"], audit, suite["files"])
                require(all(suite[k] == v for k, v in actual.items())
                        and suite["passed_subtests"] == audit["passed_subtests"],
                        "raw JUnit/hook results differ from profile summary")
        elif "benchmark_tps" in row:
            require(len(paths) >= 2, "raw benchmark evidence missing")
            check_benchmarks(read_json(paths[0]), row, revision, tree, gate)
        else:
            require(len(paths) >= 2, "manual gate requires attestation and underlying evidence")
            attestation = read_json(paths[0])
            require(attestation["revision"] == revision and attestation["tree"] == tree
                    and attestation["gate"] == gate and attestation["status"] == "PASS"
                    and isinstance(attestation["reviewer"], str) and attestation["reviewer"].strip()
                    and isinstance(attestation["checks"], str) and attestation["checks"].strip(),
                    "manual gate attestation identity or review missing")
    return len(expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "check"))
    parser.add_argument("--scope", action="append", choices=SCOPES, default=[])
    parser.add_argument("--revision")
    parser.add_argument("--tree")
    parser.add_argument("--index", type=Path)
    parser.add_argument("--evidence-dir", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "plan":
            print(json.dumps(matrix(args.scope), indent=2))
            return 0
        require(args.index and args.evidence_dir and args.evidence_dir.is_dir()
                and not args.evidence_dir.is_symlink(), "private evidence directory and index required")
        count = check_bundle(read_json(args.index), args.evidence_dir,
                             args.revision, args.tree, args.scope)
        print(f"EVIDENCE_COMPLETENESS_PASS: {count} gates; independent owner review still required")
        return 0
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
        print(f"QUALIFICATION_BLOCKED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
