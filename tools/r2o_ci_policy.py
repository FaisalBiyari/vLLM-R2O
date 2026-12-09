# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Explicit R2O test inventory and fail-closed report/workflow policy."""

import re
import xml.etree.ElementTree as ET
from pathlib import Path

# Each suite runs in a fresh pytest interpreter. Selectors intentionally
# separate supported core, companion and withheld experimental routes.
OFFLINE = (
    ("ci-policy", ("tests/standalone_tests/test_r2o_ci_policy.py",
                   "tests/standalone_tests/test_r2o_ci_runner.py",
                   "tests/standalone_tests/test_r2o_ci_evidence.py"), ""),
    ("installer", ("tests/standalone_tests/test_r2o_install_security.py",), ""),
    ("serving", ("tests/standalone_tests/test_r2o_serving_security.py",), ""),
    ("launcher", ("tests/rocm/test_r2o_launch_environment.py",), ""),
    ("environment", ("tests/rocm/test_r2o_environment_policy.py",), ""),
    ("triton-policy", ("tests/test_force_first_config.py",), ""),
    ("qr-agreement", ("tests/distributed/test_r2o_quickreduce_policy.py",), ""),
)
PROFILES = {
    "offline": OFFLINE,
    "runtime-policy": (
        ("architecture", ("tests/rocm/test_r2o_architecture.py",), ""),
        ("alu-policy", ("tests/rocm/test_r2o_alu_policy.py",
                        "tests/rocm/test_r2o_alu_selection.py"), ""),
        ("auth-integration", ("tests/entrypoints/serve/middleware/test_r2o_auth_integration.py",), ""),
        ("graph-policy", ("tests/rocm/test_r2o_graph_ownership.py",),
         "managed_graph_policy"),
        ("collective-policy", ("tests/distributed/test_r2o_quickreduce_startup.py",
                               "tests/distributed/test_r2o_rocm_communicator.py",
                               "tests/distributed/test_aiter_rms_fallback.py"), ""),
    ),
    "gfx1030-core": (
        ("native", ("tests/rocm/test_r2o_native_validation.py",), ""),
        ("graph", ("tests/rocm/test_r2o_graph_ownership.py",), ""),
        ("gemm", ("tests/rocm/test_r2o_gemm_numerics.py",), ""),
        ("attention", ("tests/rocm/test_r2o_attention_numerics.py",),
         "splitkv_dense_reference or wide_unified_attention_dense_reference"),
        ("gdn", ("tests/rocm/test_r2o_gdn_numerics.py",),
         "chunk_reference or triton"),
    ),
    "gfx1030-alu": (
        ("attention-alu", ("tests/rocm/test_r2o_attention_numerics.py",), "test_alu_"),
        ("gdn-alu", ("tests/rocm/test_r2o_gdn_numerics.py",), ""),
    ),
    "gfx1030-triton": (
        ("triton-gpu", ("tests/rocm/test_r2o_triton_selection_gpu.py",), ""),
    ),
    "gfx1030-qr": (
        ("qr-numerics-and-fallback", ("tests/rocm/test_r2o_collective_numerics.py",),
         "not test_collectives_against_rccl_and_fp64[custom]"),
    ),
    "architecture-model": (
        ("model", ("tests/rocm/test_r2o_architecture_model.py",), ""),
    ),
    "cdna-qr": (
        ("built-in-qr", ("tests/distributed/test_rocm_quick_reduce.py",), ""),
    ),
    # Not part of release eligibility. The serving router withholds this
    # legacy native route; running it requires independent peer qualification.
    "experimental-legacy-ar": (
        ("legacy-custom-ar", ("tests/rocm/test_r2o_collective_numerics.py",),
         "test_collectives_against_rccl_and_fp64[custom]"),
    ),
}
ARCHES = {
    "gfx1030-core": {"gfx1030"},
    "gfx1030-alu": {"gfx1030"},
    "gfx1030-triton": {"gfx1030"},
    "gfx1030-qr": {"gfx1030"},
    "experimental-legacy-ar": {"gfx1030"},
    "architecture-model": {"gfx1030", "gfx90a", "gfx942", "gfx950"},
    "cdna-qr": {"gfx942", "gfx950"},
}
MODEL_PROFILES = {"gfx1030-qr", "architecture-model", "cdna-qr"}
PEER_PROFILES = {"gfx1030-qr", "cdna-qr", "experimental-legacy-ar"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inventory(root):
    """Fail if a new correction test is not explicitly placed in a profile."""
    declared = {path for suites in PROFILES.values() for _, paths, _ in suites
                for path in paths}
    discovered = {p.relative_to(root).as_posix() for p in (root / "tests").rglob("test_r2o_*.py")}
    discovered.add("tests/test_force_first_config.py")
    require(not discovered - declared,
            "unclassified R2O tests: " + ", ".join(sorted(discovered - declared)))
    require(all((root / path).is_file() for path in declared),
            "declared R2O regression file is missing")
    return sorted(declared)


def validate_junit(path, profile, suite):
    """Require real executed tests; skips/xfails are not qualification passes."""
    require(path.is_file() and path.stat().st_size <= 32 * 1024 * 1024,
            "missing or oversized JUnit report")
    root = ET.parse(path).getroot()
    require(root.tag in ("testsuites", "testsuite"), "invalid JUnit root")
    cases = root.findall(".//testcase")
    require(bool(cases), "no tests executed")
    passed = expected_skips = 0
    seen = set()
    for case in cases:
        name = case.get("name", "")
        cls = case.get("classname", "")
        key = (cls, name)
        require(bool(name and cls) and key not in seen, "invalid/duplicate testcase identity")
        seen.add(key)
        require(case.find("failure") is None and case.find("error") is None,
                f"test failed: {cls}::{name}")
        skipped = case.find("skipped")
        if skipped is None:
            passed += 1
            continue
        # One deliberately unsupported ALU parameter in the historical
        # numerical matrix is not a missing dependency or hardware skip.
        allowed = (profile == "gfx1030-alu" and suite == "attention-alu"
                   and cls.endswith("test_r2o_attention_numerics")
                   and name.startswith("test_alu_backend_dense_reference[")
                   and "SPP" in name
                   and skipped.get("type") == "pytest.skip"
                   and skipped.get("message") == "SPP is deliberately FP16-only")
        require(allowed and expected_skips == 0, f"unexpected skip/xfail: {cls}::{name}")
        expected_skips += 1
    require(passed > 0, "no passing test cases")
    summaries = [root] if root.tag == "testsuite" else root.findall("testsuite")
    require(len(summaries) == 1, "expected one pytest suite summary")
    summary = summaries[0]
    require(int(summary.get("failures", "0")) == 0
            and int(summary.get("errors", "0")) == 0, "JUnit summary reports failures")
    require(int(summary.get("tests", str(len(cases)))) == len(cases)
            and int(summary.get("skipped", str(expected_skips))) == expected_skips,
            "JUnit counts disagree with reported cases")
    return {"passed": passed, "expected_skips": expected_skips, "selected": len(cases)}


def validate_workflows(root):
    """Check the fork's active workflow trust boundary, not archived YAML."""
    import yaml

    class UniqueLoader(yaml.BaseLoader):
        pass

    def mapping(loader, node):
        result = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node)
            require(key not in result, f"duplicate workflow YAML key: {key}")
            result[key] = loader.construct_object(value_node)
        return result

    UniqueLoader.add_constructor("tag:yaml.org,2002:map", mapping)
    active = sorted((root / ".github/workflows").glob("*.y*ml"))
    require(bool(active), "no active CI workflow")
    for path in active:
        require(path.name.startswith("r2o-"), f"unreviewed active workflow: {path.name}")
        source = path.read_text()
        data = yaml.load(source, Loader=UniqueLoader)
        require(isinstance(data, dict), f"invalid workflow: {path.name}")
        require(data.get("permissions") == {"contents": "read"}, "CI token must be read-only")
        events = data.get("on")
        require(isinstance(events, dict) and bool(events)
                and set(events) <= {"push", "pull_request", "workflow_dispatch"},
                "privileged/unreviewed CI event")
        require("secrets." not in source and "pull_request_target" not in source,
                "secret/privileged workflow reference")
        for event in ("push", "pull_request"):
            if event in events:
                require(isinstance(events[event], dict)
                        and events[event].get("branches") == ["main"], "CI must target main")
        jobs = data.get("jobs")
        require(isinstance(jobs, dict) and bool(jobs), "workflow contains no jobs")
        for job in jobs.values():
            require(job.get("runs-on") == "ubuntu-24.04", "CI must use ephemeral hosted runner")
            require(not set(job) & {"permissions", "uses", "environment", "container", "services",
                                    "continue-on-error"},
                    "unreviewed job-level privilege or execution environment")
            steps = job.get("steps", [])
            require(isinstance(steps, list) and bool(steps), "workflow contains no steps")
            checkouts = 0
            for step in steps:
                require("continue-on-error" not in step, "CI steps cannot ignore failures")
                if "uses" in step:
                    checkouts += 1
                    require(re.fullmatch(r"actions/checkout@[0-9a-f]{40}", step["uses"]) is not None,
                            "only SHA-pinned checkout is approved")
                    require(step.get("with") == {"persist-credentials": "false"},
                            "checkout must use the triggering revision without persisted credentials")
                if "run" in step:
                    require("$" + "{{" not in step["run"], "interpolated expression in shell")
            require(checkouts == 1, "CI job must check out exactly one triggering revision")
    return [p.name for p in active]
