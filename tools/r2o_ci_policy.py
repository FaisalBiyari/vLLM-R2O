# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Explicit R2O test inventory and fail-closed report/workflow policy."""

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

# Each suite runs in a fresh pytest interpreter. Selectors intentionally
# separate supported core, companion and withheld experimental routes.
OFFLINE = (
    ("ci-policy", ("tests/standalone_tests/test_r2o_ci_policy.py",
                   "tests/standalone_tests/test_r2o_ci_runner.py",
                   "tests/standalone_tests/test_r2o_ci_evidence.py",
                   "tests/standalone_tests/test_r2o_port.py",
                   "tests/standalone_tests/test_r2o_licensing.py",
                   "tests/standalone_tests/test_r2o_release.py",
                   "tests/standalone_tests/test_r2o_hosted_audit.py",
                   "tests/standalone_tests/test_r2o_dependency_inventory.py",
                   "tests/standalone_tests/test_r2o_dependency_closure.py",
                   "tests/standalone_tests/test_r2o_dependency_screen.py",
                   "tests/standalone_tests/test_r2o_release_preflight.py",
                   "tests/standalone_tests/test_r2o_source_catalog.py",
                   "tests/standalone_tests/test_r2o_historical_assets.py",
                   "tests/standalone_tests/test_r2o_governance.py",
                   "tests/standalone_tests/test_r2o_research_archives.py",
                   "tests/standalone_tests/test_r2o_setuptools_research.py",
                   "tests/standalone_tests/test_r2o_stage1_candidate_receipt.py",
                   "tests/standalone_tests/test_r2o_stage1_public_input.py",
                   "tests/standalone_tests/test_r2o_stage1_public_candidate.py",
                   "tests/standalone_tests/test_r2o_native_inputs.py"), ""),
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


def validate_subtest_audit(path):
    """Require independent pytest hook evidence, not an inferred XML delta."""
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 1024,
            "missing or invalid pytest report audit")
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, "duplicate pytest audit key")
            result[key] = value
        return result

    audit = json.loads(path.read_text(), object_pairs_hook=unique_pairs)
    require(isinstance(audit, dict)
            and set(audit) == {"primary_cases", "collected_cases", "passed_subtests", "nonpassing_subtests"}
            and all(type(value) is int and 0 <= value <= 10_000_000
                    for value in audit.values()), "invalid pytest report audit")
    require(audit["primary_cases"] > 0 and audit["primary_cases"] == audit["collected_cases"]
            and audit["nonpassing_subtests"] == 0,
            "missing primary cases or nonpassing pytest subtests")
    return audit


def validate_junit(path, profile, suite, audit=None, files=None):
    """Require real executed tests; skips/xfails are not qualification passes."""
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 32 * 1024 * 1024,
            "missing or oversized JUnit report")
    root = ET.parse(path).getroot()
    require(root.tag in ("testsuites", "testsuite"), "invalid JUnit root")
    summaries = [root] if root.tag == "testsuite" else root.findall("testsuite")
    require(len(summaries) == 1, "expected one pytest suite summary")
    summary = summaries[0]
    cases = summary.findall("testcase")
    require(cases == root.findall(".//testcase"), "testcases outside the pytest suite")
    expected_modules = {Path(file).stem for file in files} if files is not None else None
    observed_modules = set()
    require(bool(cases), "no tests executed")
    passed = expected_skips = 0
    seen = set()
    for case in cases:
        name = case.get("name", "")
        cls = case.get("classname", "")
        key = (cls, name)
        require(bool(name and cls) and key not in seen, "invalid/duplicate testcase identity")
        seen.add(key)
        if expected_modules is not None:
            # pytest may prefix package directories and append a unittest
            # class name; require an exact module component, never a substring.
            matches = expected_modules.intersection(cls.split("."))
            require(len(matches) == 1, "testcase outside declared suite files")
            observed_modules.update(matches)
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
    if expected_modules is not None:
        require(observed_modules == expected_modules, "missing declared suite file coverage")
        require(all(key in summary.attrib for key in ("tests", "failures", "errors", "skipped")),
                "missing pytest suite counters")
    require(int(summary.get("failures", "0")) == 0
            and int(summary.get("errors", "0")) == 0, "JUnit summary reports failures")
    reported_tests = int(summary.get("tests", str(len(cases))))
    allowed_counts = {len(cases)}
    if audit is not None:
        require(audit["primary_cases"] == audit["collected_cases"] == len(cases)
                and audit["nonpassing_subtests"] == 0,
                "pytest hook and JUnit primary cases disagree")
        # Pytest 9 may count passing subtests in tests= without emitting
        # a distinct testcase for them. Admit only independently observed
        # successful subtests; never infer their count from the XML itself.
        allowed_counts.add(len(cases) + audit["passed_subtests"])
    require(reported_tests in allowed_counts
            and int(summary.get("skipped", str(expected_skips))) == expected_skips,
            "JUnit counts disagree with reported cases")
    return {"passed": passed, "expected_skips": expected_skips, "selected": len(cases)}


# This is an independent, reviewed workflow contract. Semantic changes,
# including dependency pin updates, require explicit review of both files.
CPU_WORKFLOW_CONTRACT = r'''name: R2O CPU regression

on:
  pull_request:
    branches: [main]
  push:
    branches: [main]
  workflow_dispatch:

permissions:
  contents: read

concurrency:
  group: ${{ github.workflow }}-${{ github.ref }}
  cancel-in-progress: true

jobs:
  offline:
    if: github.event_name == 'pull_request' || github.ref == 'refs/heads/main'
    runs-on: ubuntu-24.04
    timeout-minutes: 20
    steps:
      # Install only Ubuntu archive packages on the ephemeral runner, before
      # checking out contributed code. No pip/uv/bootstrap downloads.
      - name: Install CPU test tools from signed Ubuntu repositories
        run: |
          sudo apt-get update
          sudo apt-get install -y --no-install-recommends python3-pytest python3-yaml python3-packaging python3-pip python3-venv g++ cmake openssl git
          dpkg-query -W python3 python3-pytest python3-yaml python3-packaging python3-pip python3-venv g++ cmake openssl git
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1
        with:
          persist-credentials: false
          fetch-depth: ${{ github.ref == 'refs/heads/main' && '0' || '1' }}
      - name: Validate workflow policy and execute all dependency-light regressions
        run: |
          test "$(id -u)" != 0
          /usr/bin/python3 -I -B -c 'import sys, pytest, yaml, packaging, pip; assert sys.version_info[:2] == (3, 12)'
          /usr/bin/python3 -I -B tools/run_r2o_ci.py --check
          bash -n serve.sh
          bash -n install-r2o.sh
          bash -n verify-r2o.sh
          for file in scripts/*.sh docker-r2o/*.sh; do bash -n "$file"; done
          /usr/bin/python3 -I -B tools/run_r2o_ci.py --profile offline --revision "$GITHUB_SHA" --report "$RUNNER_TEMP/r2o-cpu-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"
      - name: Reproduce exact committed source tree from pinned upstream base
        if: github.ref == 'refs/heads/main'
        run: |
          /usr/bin/python3 -I -B tools/r2o_port.py --repo "$GITHUB_WORKSPACE" export --revision "$GITHUB_SHA" --output "$RUNNER_TEMP/r2o-port-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"
      - name: Export sanitized passing evidence
        if: github.ref == 'refs/heads/main'
        run: |
          /usr/bin/python3 -I -B tools/r2o_ci_evidence.py --input "$RUNNER_TEMP/r2o-cpu-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT" --output "$RUNNER_TEMP/r2o-evidence-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT" --revision "$GITHUB_SHA" --tree "$(git rev-parse "$GITHUB_SHA^{tree}")"
      - name: Upload sanitized passing evidence
        if: github.ref == 'refs/heads/main'
        uses: actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9
        with:
          name: r2o-cpu-${{ github.sha }}-${{ github.run_attempt }}
          path: ${{ runner.temp }}/r2o-evidence-${{ github.run_id }}-${{ github.run_attempt }}
          if-no-files-found: error
          retention-days: 30
          include-hidden-files: false
          overwrite: false
'''


AUDIT_WORKFLOW_CONTRACT = r'''name: R2O preliminary source audit

on:
  workflow_dispatch:
  push:
    branches: [main]
    paths:
      - '.github/workflows/r2o-source-audit.yml'
      - 'tools/r2o_hosted_source_audit.py'

permissions:
  contents: read

concurrency:
  group: ${{ github.workflow }}-${{ github.ref }}
  cancel-in-progress: true

jobs:
  audit:
    if: github.ref == 'refs/heads/main'
    runs-on: ubuntu-24.04
    timeout-minutes: 40
    steps:
      - name: Retrieve pinned scanner before checkout
        run: |
          set -eu
          umask 077
          mkdir "$RUNNER_TEMP/r2o-scanner"
          cd "$RUNNER_TEMP/r2o-scanner"
          curl -q --globoff --proto '=https' --proto-redir '=https' --tlsv1.2 --fail --silent --show-error --location --max-redirs 5 --connect-timeout 30 --max-time 180 --output scanner.tar.gz -- https://github.com/gitleaks/gitleaks/releases/download/v8.30.1/gitleaks_8.30.1_linux_x64.tar.gz
          echo '551f6fc83ea457d62a0d98237cbad105af8d557003051f41f3e7ca7b3f2470eb  scanner.tar.gz' | sha256sum --check --status
          tar -xOzf scanner.tar.gz gitleaks > gitleaks
          chmod 700 gitleaks
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1
        with:
          persist-credentials: false
          fetch-depth: 0
      - name: Scan local reachable history and exact tracked blobs
        env:
          R2O_PRIVATE_REPOSITORY: ${{ github.event.repository.private }}
        run: |
          test "$(id -u)" != 0
          /usr/bin/python3 -I -B tools/r2o_hosted_source_audit.py --repo "$GITHUB_WORKSPACE" --revision "$GITHUB_SHA" --scanner "$RUNNER_TEMP/r2o-scanner/gitleaks" --output "$RUNNER_TEMP/r2o-source-audit.json"
      - name: Upload counts-only preliminary report
        uses: actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9
        with:
          name: r2o-source-audit-${{ github.sha }}-${{ github.run_attempt }}
          path: ${{ runner.temp }}/r2o-source-audit.json
          if-no-files-found: error
          retention-days: 30
          include-hidden-files: false
          overwrite: false
'''


DEPENDENCY_WORKFLOW_CONTRACT = r'''name: R2O dependency publisher inventory

on:
  workflow_dispatch:
  push:
    branches: [main]
    paths:
      - '.github/workflows/r2o-dependency-inventory.yml'
      - 'tools/r2o_dependency_inventory.py'
      - 'tools/r2o_install_lock.py'
      - 'tools/r2o_dependency_closure.py'
      - 'tools/r2o_dependency_screen.py'
      - 'tools/r2o_check_environment.py'
      - 'requirements/rocm.txt'
      - 'requirements/common.txt'

permissions:
  contents: read

concurrency:
  group: ${{ github.workflow }}-${{ github.ref }}
  cancel-in-progress: true

jobs:
  inventory:
    if: github.ref == 'refs/heads/main'
    runs-on: ubuntu-24.04
    timeout-minutes: 35
    steps:
      - name: Install trusted metadata parser from signed Ubuntu repository
        run: |
          sudo apt-get update
          sudo apt-get install -y --no-install-recommends python3-packaging python3-pip
          dpkg-query -W python3-packaging python3-pip
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1
        with:
          persist-credentials: false
          fetch-depth: 1
      - name: Observe and inspect bounded publisher artifacts without package installation
        run: |
          test "$(id -u)" != 0
          test "$(git rev-parse HEAD)" = "$GITHUB_SHA"
          /usr/bin/python3 -I -B tools/r2o_dependency_inventory.py --probe --revision "$GITHUB_SHA" --output "$RUNNER_TEMP/r2o-dependency-inventory.json"
      - name: Observe supplemental device and compiler alternatives
        run: |
          /usr/bin/python3 -I -B tools/r2o_dependency_inventory.py --supplemental --probe --revision "$GITHUB_SHA" --output "$RUNNER_TEMP/r2o-dependency-supplemental.json"
      - name: Resolve research-only dependency metadata without installation
        run: |
          /usr/bin/python3 -I -B tools/r2o_dependency_closure.py --base "$RUNNER_TEMP/r2o-dependency-inventory.json" --supplemental "$RUNNER_TEMP/r2o-dependency-supplemental.json" --source "$GITHUB_WORKSPACE" --revision "$GITHUB_SHA" --output "$RUNNER_TEMP/r2o-dependency-closure.json"
      - name: Compare unapproved graphs and screen public package identities
        run: |
          /usr/bin/python3 -I -B tools/r2o_dependency_screen.py --base "$RUNNER_TEMP/r2o-dependency-inventory.json" --supplemental "$RUNNER_TEMP/r2o-dependency-supplemental.json" --closure "$RUNNER_TEMP/r2o-dependency-closure.json" --revision "$GITHUB_SHA" --output "$RUNNER_TEMP/r2o-dependency-screen.json"
      - name: Upload unapproved publisher inventory
        uses: actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9
        with:
          name: r2o-dependency-inventory-${{ github.sha }}-${{ github.run_attempt }}
          path: |
            ${{ runner.temp }}/r2o-dependency-inventory.json
            ${{ runner.temp }}/r2o-dependency-supplemental.json
            ${{ runner.temp }}/r2o-dependency-closure.json
            ${{ runner.temp }}/r2o-dependency-screen.json
          if-no-files-found: error
          retention-days: 30
          include-hidden-files: false
          overwrite: false
'''


SOURCE_CATALOG_CONTRACT = r'''name: R2O preliminary source catalog

on:
  workflow_dispatch:
  push:
    branches: [main]
    paths:
      - '.github/workflows/r2o-source-catalog.yml'
      - 'tools/r2o_source_catalog.py'

permissions:
  contents: read

concurrency:
  group: ${{ github.workflow }}-${{ github.ref }}
  cancel-in-progress: true

jobs:
  source-catalog:
    if: github.ref == 'refs/heads/main'
    runs-on: ubuntu-24.04
    timeout-minutes: 20
    steps:
      - name: Retrieve pinned Syft scanner before checkout
        run: |
          set -eu
          umask 077
          mkdir "$RUNNER_TEMP/r2o-syft"
          cd "$RUNNER_TEMP/r2o-syft"
          curl -q --globoff --proto '=https' --proto-redir '=https' --tlsv1.2 --fail --silent --show-error --location --max-redirs 5 --connect-timeout 30 --max-time 180 --output syft.tar.gz -- https://github.com/anchore/syft/releases/download/v1.57.2/syft_1.57.2_linux_amd64.tar.gz
          echo 'ad92bd3ec1b94a3df01d4d0aec199afa9c42b72e86da436ff5f837914d32706b  syft.tar.gz' | sha256sum --check --status
          tar -xOzf syft.tar.gz syft > syft
          chmod 700 syft
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1
        with:
          persist-credentials: false
          fetch-depth: 0
      - name: Catalog exact candidate source blobs and supplemental privacy indicators
        env:
          R2O_PRIVATE_REPOSITORY: ${{ github.event.repository.private }}
        run: |
          test "$(id -u)" != 0
          /usr/bin/python3 -I -B tools/r2o_source_catalog.py --repo "$GITHUB_WORKSPACE" --revision "$GITHUB_SHA" --syft "$RUNNER_TEMP/r2o-syft/syft" --output "$RUNNER_TEMP/r2o-source-catalog"
      - name: Upload counts-only preliminary source catalog summary
        uses: actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9
        with:
          name: r2o-source-catalog-summary-${{ github.sha }}-${{ github.run_attempt }}
          path: ${{ runner.temp }}/r2o-source-catalog/source-catalog-summary.json
          if-no-files-found: error
          retention-days: 30
          include-hidden-files: false
          overwrite: false
      - name: Upload private-only preliminary catalog and changed-path review
        if: github.event.repository.private == true
        uses: actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9
        with:
          name: r2o-private-source-catalog-${{ github.sha }}-${{ github.run_attempt }}
          path: |
            ${{ runner.temp }}/r2o-source-catalog/private/source.cdx.json
            ${{ runner.temp }}/r2o-source-catalog/private/source-review.json
          if-no-files-found: error
          retention-days: 30
          include-hidden-files: false
          overwrite: false
'''


HISTORICAL_ASSETS_CONTRACT = r'''name: R2O private historical artifact review

on:
  workflow_dispatch:
  push:
    branches: [main]
    paths:
      - '.github/workflows/r2o-historical-assets.yml'
      - 'tools/r2o_historical_assets.py'

permissions:
  contents: read

concurrency:
  group: ${{ github.workflow }}-${{ github.ref }}
  cancel-in-progress: true

jobs:
  review:
    if: github.ref == 'refs/heads/main' && github.event.repository.private == true
    runs-on: ubuntu-24.04
    timeout-minutes: 25
    steps:
      - name: Retrieve exact historical draft assets with read-only token before checkout
        env:
          GH_TOKEN: ${{ github.token }}
        run: |
          set -eu
          umask 077
          mkdir -p "$RUNNER_TEMP/r2o-historical-assets/files"
          cd "$RUNNER_TEMP/r2o-historical-assets/files"
          if ! gh api --method GET -H 'Accept: application/octet-stream' "repos/$GITHUB_REPOSITORY/releases/assets/837496540" > alu_attn-0.13.1-cp312-cp312-linux_x86_64.whl ||
             ! gh api --method GET -H 'Accept: application/octet-stream' "repos/$GITHUB_REPOSITORY/releases/assets/837496571" > vllm-0.12.0+rocm101-cp312-cp312-linux_x86_64.whl ||
             ! gh api --method GET -H 'Accept: application/octet-stream' "repos/$GITHUB_REPOSITORY/releases/assets/837496583" > SHA256SUMS.txt; then
            echo 'HISTORICAL_ASSET_DOWNLOAD_BLOCKED; continue tracked-binary triage only.'
            exit 0
          fi
          printf '%s\n' 'b9718e855e63f11aeaf7d87fa8384c48ef6353eb369d311550203ea07a0e4e02  alu_attn-0.13.1-cp312-cp312-linux_x86_64.whl' 'e678b4559ff071a89bc9a34741a4ff7e00d48c4bd5d998d122bd4aa5a0afb3bb  vllm-0.12.0+rocm101-cp312-cp312-linux_x86_64.whl' '72eb8f38c3418a4159009c284ed452727cf0bcb19d7c3851e07431ac65d1fd39  SHA256SUMS.txt' | sha256sum --check --status
          touch ../DOWNLOAD_COMPLETE
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1
        with:
          persist-credentials: false
          fetch-depth: 0
      - name: Inspect exact tracked binaries and historical archives without executing them
        env:
          R2O_PRIVATE_REPOSITORY: ${{ github.event.repository.private }}
        run: |
          test "$(id -u)" != 0
          /usr/bin/python3 -I -B tools/r2o_historical_assets.py --repo "$GITHUB_WORKSPACE" --revision "$GITHUB_SHA" --assets "$RUNNER_TEMP/r2o-historical-assets" --output "$RUNNER_TEMP/r2o-historical-review"
      - name: Upload private review only, never wheels or raw matched strings
        if: github.event.repository.private == true
        uses: actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9
        with:
          name: r2o-private-historical-review-${{ github.sha }}-${{ github.run_attempt }}
          path: |
            ${{ runner.temp }}/r2o-historical-review/summary.json
            ${{ runner.temp }}/r2o-historical-review/private-binary-review.json
          if-no-files-found: error
          retention-days: 7
          include-hidden-files: false
          overwrite: false
'''


RESEARCH_ARCHIVES_CONTRACT = r'''name: R2O frozen research archive verification

on:
  workflow_dispatch:
  push:
    branches: [main]
    paths:
      - '.github/workflows/r2o-research-archives.yml'
      - 'tools/r2o_research_archives.py'
      - 'tools/r2o_setuptools_research.py'
      - 'tools/r2o_stage1_research.py'
      - 'tools/r2o_stage1_cpu.py'
      - 'tools/r2o_stage1_native.py'
      - 'tools/r2o_stage1_followup.py'
      - 'tools/r2o_stage1_candidate.py'
      - 'setup.py'
      - 'pyproject.toml'
      - 'vllm/envs.py'
      - 'vllm/r2o_env.py'
      - 'requirements/common.txt'
      - 'requirements/rocm.txt'
      - 'vllm/entrypoints/serve/utils/api_utils.py'
      - 'vllm/entrypoints/launchers/run_batch.py'
      - 'vllm/distributed/kv_transfer/kv_connector/v1/hf3fs/hf3fs_metadata_server.py'

permissions:
  contents: read
  actions: read

concurrency:
  group: ${{ github.workflow }}-${{ github.ref }}
  cancel-in-progress: true

jobs:
  verify:
    if: github.ref == 'refs/heads/main' && github.event.repository.private == true
    runs-on: ubuntu-24.04
    timeout-minutes: 60
    steps:
      - name: Reclaim unused Android NDK capacity on disposable hosted image only
        run: |
          set -eu
          test "$RUNNER_ENVIRONMENT" = github-hosted
          test "$RUNNER_OS" = Linux
          test "$GITHUB_REF" = refs/heads/main
          before="$(df -B1 --output=avail "$RUNNER_TEMP" | tail -n 1 | tr -d ' ')"
          # The official ubuntu-24.04 image includes Android NDK toolchains.
          # R2O's CPU/HIP guest never uses them. Only reclaim this fixed
          # preinstalled directory, before checkout or candidate execution.
          # Never prune Docker indiscriminately or remove user/host data.
          if [ "$before" -lt 25769803776 ] &&
             [ "${ANDROID_HOME:-}" = /usr/local/lib/android/sdk ] &&
             [ -d /usr/local/lib/android/sdk/ndk ] &&
             [ "$(realpath -e -- /usr/local/lib/android/sdk/ndk)" = /usr/local/lib/android/sdk/ndk ] &&
             [ "$(stat -c %d -- /usr/local/lib/android/sdk/ndk)" = "$(stat -c %d -- "$RUNNER_TEMP")" ]; then
            mounts="$(findmnt -rn -o TARGET)"
            if ! printf '%s\n' "$mounts" | grep -Eq '^/usr/local/lib/android/sdk/ndk(/|$)'; then
              sudo rm -rf --one-file-system -- /usr/local/lib/android/sdk/ndk
            fi
          fi
          after="$(df -B1 --output=avail "$RUNNER_TEMP" | tail -n 1 | tr -d ' ')"
          printf 'hosted_storage_before_bytes=%s\nhosted_storage_after_bytes=%s\n' "$before" "$after"
      - name: Select a private hosted-runner scratch volume
        run: |
          set -eu
          test "$RUNNER_ENVIRONMENT" = github-hosted
          test "$RUNNER_OS" = Linux
          umask 077
          scratch="$(mktemp -d "$RUNNER_TEMP/r2o-scratch.XXXXXXXX")"
          if [ -d /mnt ] && [ ! -L /mnt ] && [ "$(findmnt -n -o TARGET --target /mnt)" = /mnt ]; then
            root_free="$(df -B1 --output=avail "$scratch" | tail -n 1 | tr -d ' ')"
            mount_free="$(df -B1 --output=avail /mnt | tail -n 1 | tr -d ' ')"
            if [ "$mount_free" -gt "$root_free" ]; then
              rmdir -- "$scratch"
              scratch="$(sudo mktemp -d /mnt/r2o-scratch.XXXXXXXX)"
              sudo chown "$(id -u):$(id -g)" "$scratch"
              test -d "$scratch" && test ! -L "$scratch" && test -O "$scratch"
            fi
          fi
          printf 'TMPDIR=%s\n' "$scratch" >> "$GITHUB_ENV"
          printf 'research_scratch_free_bytes=%s\n' "$(df -B1 --output=avail "$scratch" | tail -n 1 | tr -d ' ')"
      - name: Retrieve exact previously reviewed metadata artifact
        env:
          GH_TOKEN: ${{ github.token }}
        run: |
          set -eu
          umask 077
          gh api --method GET "repos/$GITHUB_REPOSITORY/actions/artifacts/16382421032/zip" > "$RUNNER_TEMP/frozen-closure.zip"
          printf '%s\n' "9a3692914aaba6693b023977dfa699a177fd2d22a97172a2cb4c8ddb71b2cb3e  $RUNNER_TEMP/frozen-closure.zip" | sha256sum --check --status
      - name: Install trusted parser from signed Ubuntu archive
        run: |
          sudo apt-get update
          sudo apt-get install -y --no-install-recommends python3-packaging python3-pip binutils bubblewrap
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1
        with:
          persist-credentials: false
          fetch-depth: 1
      - name: Verify exact frozen archives and export unapproved manifests
        run: |
          test "$(id -u)" != 0
          test "$(git rev-parse HEAD)" = "$GITHUB_SHA"
          /usr/bin/python3 -I -B tools/r2o_research_archives.py --input "$RUNNER_TEMP/frozen-closure.zip" --output "$RUNNER_TEMP/r2o-research-archives" --revision "$GITHUB_SHA"
      - name: Diagnose rejected wheel and inspect exact setuptools alternatives
        run: |
          /usr/bin/python3 -I -B tools/r2o_setuptools_research.py --input "$RUNNER_TEMP/frozen-closure.zip" --source "$GITHUB_WORKSPACE" --revision "$GITHUB_SHA" --output "$RUNNER_TEMP/r2o-research-archives/setuptools-research.json"
      - name: Inspect extension alternatives, native links and selector source
        run: |
          /usr/bin/python3 -I -B tools/r2o_stage1_research.py --input "$RUNNER_TEMP/frozen-closure.zip" --source "$GITHUB_WORKSPACE" --revision "$GITHUB_SHA" --output "$RUNNER_TEMP/r2o-research-archives/stage1-remediation.json"
      - name: Compare FFI candidates and isolated setuptools CPU subset
        run: |
          /usr/bin/python3 -I -B tools/r2o_stage1_cpu.py --input "$RUNNER_TEMP/frozen-closure.zip" --source "$GITHUB_WORKSPACE" --revision "$GITHUB_SHA" --output "$RUNNER_TEMP/r2o-research-archives/stage1-cpu.json"
      - name: Upload only unapproved reports, never package archives
        uses: actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9
        with:
          name: r2o-research-archives-${{ github.sha }}-${{ github.run_attempt }}
          path: |
            ${{ runner.temp }}/r2o-research-archives/archive-verification.json
            ${{ runner.temp }}/r2o-research-archives/torch_matched-acquisition.json
            ${{ runner.temp }}/r2o-research-archives/historical_simulated_exception-acquisition.json
            ${{ runner.temp }}/r2o-research-archives/setuptools-research.json
            ${{ runner.temp }}/r2o-research-archives/stage1-remediation.json
            ${{ runner.temp }}/r2o-research-archives/stage1-cpu.json
            ${{ runner.temp }}/r2o-research-archives/stage1-followup.json
          if-no-files-found: error
          retention-days: 30
          include-hidden-files: false
          overwrite: false
'''


STAGE1_EVIDENCE_CONTRACT = r'''name: R2O Stage 1 independent evidence review

on:
  workflow_dispatch:
  push:
    branches: [main]
    paths:
      - '.github/workflows/r2o-stage1-evidence.yml'
      - 'tools/r2o_stage1_evidence.py'

permissions:
  contents: read
  actions: read

concurrency:
  group: ${{ github.workflow }}-${{ github.ref }}
  cancel-in-progress: true

jobs:
  review:
    if: github.ref == 'refs/heads/main' && github.event.repository.private == true
    runs-on: ubuntu-24.04
    timeout-minutes: 15
    steps:
      - name: Retrieve authenticated frozen research evidence
        env:
          GH_TOKEN: ${{ github.token }}
        run: |
          set -eu
          umask 077
          test "$RUNNER_ENVIRONMENT" = github-hosted
          mkdir "$RUNNER_TEMP/r2o-stage1-input"
          cd "$RUNNER_TEMP/r2o-stage1-input"
          gh api --method GET "repos/$GITHUB_REPOSITORY/actions/artifacts/16551425323/zip" > research.zip
          printf '%s\n' 'e312c2b225dd84ad5361100f9bf90c7e16a367c5deb33a2b353a420e536de92c  research.zip' | sha256sum --check --status
          gh api --method GET "repos/$GITHUB_REPOSITORY/actions/artifacts/16382421032/zip" > frozen.zip
          printf '%s\n' '9a3692914aaba6693b023977dfa699a177fd2d22a97172a2cb4c8ddb71b2cb3e  frozen.zip' | sha256sum --check --status
      - name: Install trusted parser from signed Ubuntu archive
        run: |
          sudo apt-get update
          sudo apt-get install -y --no-install-recommends python3-packaging python3-pip
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1
        with:
          persist-credentials: false
          fetch-depth: 0
      - name: Verify historical source and independently review reports
        id: evidence
        run: |
          set -eu
          umask 077
          test "$(id -u)" != 0
          test "$(git rev-parse HEAD)" = "$GITHUB_SHA"
          revision=a3da06e15ebc7d693c5261290a000f00dd26ec5b
          test "$(git rev-parse "$revision^{tree}")" = acdbe66db1f628052951386ee7bd2a542e8e151f
          git worktree add --detach "$RUNNER_TEMP/r2o-stage1-source" "$revision" >/dev/null
          /usr/bin/python3 -I -B tools/r2o_stage1_evidence.py --artifact "$RUNNER_TEMP/r2o-stage1-input/research.zip" --artifact-sha256 e312c2b225dd84ad5361100f9bf90c7e16a367c5deb33a2b353a420e536de92c --frozen-input "$RUNNER_TEMP/r2o-stage1-input/frozen.zip" --source "$RUNNER_TEMP/r2o-stage1-source" --revision "$revision" --output "$RUNNER_TEMP/r2o-stage1-review.json"
      - name: Upload only independent consistency report
        if: always() && steps.evidence.outcome != 'skipped'
        uses: actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9
        with:
          name: r2o-stage1-evidence-${{ github.sha }}-${{ github.run_attempt }}
          path: ${{ runner.temp }}/r2o-stage1-review.json
          if-no-files-found: error
          retention-days: 30
          include-hidden-files: false
          overwrite: false
'''


PUBLIC_INPUT_CONTRACT = r'''
name: R2O public Stage 1 baseline reconstruction

on:
  workflow_dispatch:
  push:
    branches: [main]
    paths:
      - '.github/workflows/r2o-stage1-public-input.yml'
      - 'tools/r2o_stage1_public_input.py'
      - 'tools/r2o_stage1_public_pins.txt'
      - 'tools/r2o_dependency_inventory.py'
      - 'tools/r2o_dependency_closure.py'
      - 'tools/r2o_stage1_research.py'
      - 'tools/r2o_install_lock.py'
      - 'tools/r2o_check_environment.py'
      - 'requirements/common.txt'
      - 'requirements/rocm.txt'

permissions:
  contents: read

concurrency:
  group: ${{ github.workflow }}-${{ github.ref }}
  cancel-in-progress: true

jobs:
  reconstruct:
    if: github.repository == 'FaisalBiyari/vLLM-R2O' && github.ref == 'refs/heads/main' && github.event.repository.private == false
    runs-on: ubuntu-24.04
    timeout-minutes: 35
    steps:
      - name: Install trusted parser from signed Ubuntu archive
        run: |
          sudo apt-get update
          sudo apt-get install -y --no-install-recommends python3-packaging python3-pip binutils
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1
        with:
          persist-credentials: false
          fetch-depth: 1
      - name: Reconstruct only the exact public publisher graphs
        id: reconstruct
        run: |
          set -eu
          umask 077
          test "$RUNNER_ENVIRONMENT" = github-hosted
          test "$RUNNER_OS" = Linux
          test "$GITHUB_REF" = refs/heads/main
          test "$(id -u)" != 0
          test "$(git rev-parse HEAD)" = "$GITHUB_SHA"
          scratch="$(mktemp -d "$RUNNER_TEMP/r2o-public-baseline.XXXXXXXX")"
          export TMPDIR="$scratch"
          rc=0
          /usr/bin/python3 -I -B tools/r2o_stage1_public_input.py --source "$GITHUB_WORKSPACE" --revision "$GITHUB_SHA" --output "$RUNNER_TEMP/r2o-public-baseline-summary.json" > "$scratch/private.log" 2>&1 || rc=$?
          printf 'public_baseline_exit=%s\n' "$rc"
          exit "$rc"
      - name: Upload only the allowlisted unapproved summary
        if: always() && steps.reconstruct.outcome != 'skipped'
        uses: actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9
        with:
          name: r2o-public-baseline-${{ github.sha }}-${{ github.run_attempt }}
          path: ${{ runner.temp }}/r2o-public-baseline-summary.json
          if-no-files-found: error
          retention-days: 30
          include-hidden-files: false
          overwrite: false
'''


PUBLIC_CANDIDATE_CONTRACT = r'''
name: R2O public Stage 1 offline candidate

on:
  workflow_dispatch:
  push:
    branches: [main]
    paths:
      - '.github/workflows/r2o-stage1-public-candidate.yml'
      - 'tools/r2o_stage1_*.py'
      - 'tools/r2o_stage1_public_pins.txt'
      - 'tools/r2o_research_archives.py'
      - 'tools/r2o_setuptools_research.py'
      - 'tools/r2o_dependency_*.py'
      - 'tools/r2o_install_lock.py'
      - 'tools/r2o_check_environment.py'
      - 'setup.py'
      - 'pyproject.toml'
      - 'requirements/common.txt'
      - 'requirements/rocm.txt'
      - 'vllm/envs.py'
      - 'vllm/r2o_env.py'
      - 'vllm/entrypoints/serve/utils/api_utils.py'
      - 'vllm/entrypoints/launchers/run_batch.py'
      - 'vllm/distributed/kv_transfer/kv_connector/v1/hf3fs/hf3fs_metadata_server.py'

permissions:
  contents: read

concurrency:
  group: ${{ github.workflow }}-${{ github.ref }}
  cancel-in-progress: true

jobs:
  candidate:
    if: github.repository == 'FaisalBiyari/vLLM-R2O' && github.ref == 'refs/heads/main' && github.event.repository.private == false
    runs-on: ubuntu-24.04
    timeout-minutes: 70
    steps:
      - name: Recover capacity from unused preinstalled toolchains only
        run: |
          set -eu
          test "$RUNNER_ENVIRONMENT" = github-hosted
          test "$RUNNER_OS" = Linux
          test "$GITHUB_REF" = refs/heads/main
          before="$(df -B1 --output=avail "$RUNNER_TEMP" | tail -n 1 | tr -d ' ')"
          free="$before"
          # Fixed SDK subdirectories on this disposable image; never prune
          # Docker, system runtimes, user data or the whole Android SDK.
          for target in /usr/local/lib/android/sdk/ndk /usr/local/lib/android/sdk/platforms /usr/local/lib/android/sdk/build-tools /usr/local/lib/android/sdk/system-images /usr/share/dotnet/sdk; do
            test "$free" -lt 27917287424 || break
            case "$target" in
              /usr/local/lib/android/sdk/*) test "${ANDROID_HOME:-}" = /usr/local/lib/android/sdk || continue ;;
              /usr/share/dotnet/sdk) ;;
              *) exit 1 ;;
            esac
            test -d "$target" && test ! -L "$target" || continue
            test "$(realpath -e -- "$target")" = "$target" || continue
            test "$(stat -c %d -- "$target")" = "$(stat -c %d -- "$RUNNER_TEMP")" || continue
            mounts="$(findmnt -rn -o TARGET)"
            if printf '%s\n' "$mounts" | awk -v p="$target" '$0 == p || index($0, p "/") == 1 {found=1} END {exit !found}'; then
              continue
            fi
            sudo rm -rf --one-file-system -- "$target"
            free="$(df -B1 --output=avail "$RUNNER_TEMP" | tail -n 1 | tr -d ' ')"
          done
          printf 'hosted_storage_before_bytes=%s\nhosted_storage_after_bytes=%s\n' "$before" "$free"
      - name: Install trusted parser from signed Ubuntu archive
        run: |
          sudo apt-get update
          sudo apt-get install -y --no-install-recommends python3-packaging python3-pip binutils bubblewrap
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1
        with:
          persist-credentials: false
          fetch-depth: 1
      - name: Select private scratch and execute only the reviewed candidate
        id: candidate
        run: |
          set -eu
          umask 077
          test "$RUNNER_ENVIRONMENT" = github-hosted
          test "$RUNNER_OS" = Linux
          test "$GITHUB_REF" = refs/heads/main
          test "$(id -u)" != 0
          test "$(git rev-parse HEAD)" = "$GITHUB_SHA"
          scratch="$(mktemp -d "$RUNNER_TEMP/r2o-public-candidate.XXXXXXXX")"
          if [ -d /mnt ] && [ ! -L /mnt ] && [ "$(findmnt -n -o TARGET --target /mnt)" = /mnt ]; then
            root_free="$(df -B1 --output=avail "$scratch" | tail -n 1 | tr -d ' ')"
            mount_free="$(df -B1 --output=avail /mnt | tail -n 1 | tr -d ' ')"
            if [ "$mount_free" -gt "$root_free" ]; then
              rmdir -- "$scratch"
              scratch="$(sudo mktemp -d /mnt/r2o-public-candidate.XXXXXXXX)"
              sudo chown "$(id -u):$(id -g)" "$scratch"
              test -d "$scratch" && test ! -L "$scratch" && test -O "$scratch"
            fi
          fi
          export TMPDIR="$scratch"
          rc=0
          /usr/bin/python3 -I -B tools/r2o_stage1_public_candidate.py --source "$GITHUB_WORKSPACE" --revision "$GITHUB_SHA" --output "$RUNNER_TEMP/r2o-public-candidate-summary.json" > "$scratch/private.log" 2>&1 || rc=$?
          printf 'public_candidate_exit=%s\n' "$rc"
          exit "$rc"
      - name: Upload only the allowlisted unapproved summary
        if: always() && steps.candidate.outcome != 'skipped'
        uses: actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9
        with:
          name: r2o-public-candidate-${{ github.sha }}-${{ github.run_attempt }}
          path: ${{ runner.temp }}/r2o-public-candidate-summary.json
          if-no-files-found: error
          retention-days: 30
          include-hidden-files: false
          overwrite: false
'''


def validate_workflows(root):
    """Fail closed on changes to the supported hosted CI workflows."""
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
    contracts = {"r2o-cpu.yml": CPU_WORKFLOW_CONTRACT,
                 "r2o-source-audit.yml": AUDIT_WORKFLOW_CONTRACT,
                 "r2o-dependency-inventory.yml": DEPENDENCY_WORKFLOW_CONTRACT,
                 "r2o-source-catalog.yml": SOURCE_CATALOG_CONTRACT,
                 "r2o-historical-assets.yml": HISTORICAL_ASSETS_CONTRACT,
                 "r2o-research-archives.yml": RESEARCH_ARCHIVES_CONTRACT,
                 "r2o-stage1-evidence.yml": STAGE1_EVIDENCE_CONTRACT,
                 "r2o-stage1-public-input.yml": PUBLIC_INPUT_CONTRACT,
                 "r2o-stage1-public-candidate.yml": PUBLIC_CANDIDATE_CONTRACT}
    require([p.name for p in active] == sorted(contracts),
            "unreviewed or missing active CI workflow")
    for path in active:
        require(path.is_file() and not path.is_symlink(),
                "active CI workflow must be a regular file")
        data = yaml.load(path.read_text(), Loader=UniqueLoader)
        expected = yaml.load(contracts[path.name], Loader=UniqueLoader)
        require(data == expected,
                "active CI workflow deviates from the reviewed security and execution contract")
    return [p.name for p in active]
