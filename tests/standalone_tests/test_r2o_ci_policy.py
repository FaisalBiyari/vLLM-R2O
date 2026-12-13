# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for the release-gate policy, with synthetic reports."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("r2o_ci_policy", ROOT / "tools/r2o_ci_policy.py")
policy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(policy)

WORKFLOW = (ROOT / ".github/workflows/r2o-cpu.yml").read_text()
AUDIT_WORKFLOW = (ROOT / ".github/workflows/r2o-source-audit.yml").read_text()
DEPENDENCY_WORKFLOW = (ROOT / ".github/workflows/r2o-dependency-inventory.yml").read_text()
SOURCE_CATALOG_WORKFLOW = (ROOT / ".github/workflows/r2o-source-catalog.yml").read_text()
HISTORICAL_ASSETS_WORKFLOW = (ROOT / ".github/workflows/r2o-historical-assets.yml").read_text()
RESEARCH_ARCHIVES_WORKFLOW = (ROOT / ".github/workflows/r2o-research-archives.yml").read_text()
STAGE1_EVIDENCE_WORKFLOW = (ROOT / ".github/workflows/r2o-stage1-evidence.yml").read_text()
PUBLIC_INPUT_WORKFLOW = (ROOT / ".github/workflows/r2o-stage1-public-input.yml").read_text()
PUBLIC_CANDIDATE_WORKFLOW = (ROOT / ".github/workflows/r2o-stage1-public-candidate.yml").read_text()
WORKFLOW_NAMES = ["r2o-cpu.yml", "r2o-dependency-inventory.yml", "r2o-historical-assets.yml", "r2o-research-archives.yml", "r2o-source-audit.yml",
                  "r2o-source-catalog.yml", "r2o-stage1-evidence.yml",
                  "r2o-stage1-public-candidate.yml", "r2o-stage1-public-input.yml"]


class PolicyTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.xml = self.root / "junit.xml"
        self.workflows = self.root / ".github/workflows"
        self.workflows.mkdir(parents=True)
        (self.workflows / "r2o-source-audit.yml").write_text(AUDIT_WORKFLOW)
        (self.workflows / "r2o-dependency-inventory.yml").write_text(DEPENDENCY_WORKFLOW)
        (self.workflows / "r2o-source-catalog.yml").write_text(SOURCE_CATALOG_WORKFLOW)
        (self.workflows / "r2o-historical-assets.yml").write_text(HISTORICAL_ASSETS_WORKFLOW)
        (self.workflows / "r2o-research-archives.yml").write_text(RESEARCH_ARCHIVES_WORKFLOW)
        (self.workflows / "r2o-stage1-evidence.yml").write_text(STAGE1_EVIDENCE_WORKFLOW)
        (self.workflows / "r2o-stage1-public-input.yml").write_text(PUBLIC_INPUT_WORKFLOW)
        (self.workflows / "r2o-stage1-public-candidate.yml").write_text(PUBLIC_CANDIDATE_WORKFLOW)

    def report(self, cases, profile="offline", suite="installer", summary=""):
        self.xml.write_text(f"<testsuites><testsuite {summary}>{cases}</testsuite></testsuites>")
        return policy.validate_junit(self.xml, profile, suite)

    def test_real_cases_pass(self):
        self.assertEqual(self.report('<testcase classname="a" name="one"/>'
                                     '<testcase classname="a" name="two"/>'),
                         {"passed": 2, "expected_skips": 0, "selected": 2})

    def test_zero_failed_skipped_and_xfail_never_pass(self):
        for cases in ("", '<testcase classname="a" name="x"><failure/></testcase>',
                      '<testcase classname="a" name="x"><error/></testcase>',
                      '<testcase classname="a" name="x"><skipped message="no GPU"/></testcase>',
                      '<testcase classname="a" name="x"><skipped type="pytest.xfail"/></testcase>',
                      '<testcase classname="a" name="x"/><testcase classname="a" name="x"/>'):
            with self.subTest(cases=cases), self.assertRaises(ValueError):
                self.report(cases)
        with self.assertRaises(ValueError):
            self.report('<testcase classname="a" name="x"/>', summary='failures="1"')

    def test_junit_subtest_counts_require_independent_audit(self):
        self.xml.write_text('<testsuite tests="3" failures="0" errors="0" skipped="0">'
                            '<testcase classname="a" name="one"/></testsuite>')
        with self.assertRaisesRegex(ValueError, "counts disagree"):
            policy.validate_junit(self.xml, "offline", "installer")
        path = self.root / "audit.json"
        audit = {"primary_cases": 1, "collected_cases": 1, "passed_subtests": 2, "nonpassing_subtests": 0}
        path.write_text(json.dumps(audit))
        self.assertEqual(policy.validate_junit(self.xml, "offline", "installer",
                                               policy.validate_subtest_audit(path)),
                         {"passed": 1, "expected_skips": 0, "selected": 1})
        for change in ({"primary_cases": 2}, {"passed_subtests": 1}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                policy.validate_junit(self.xml, "offline", "installer", {**audit, **change})
        for change in ({"primary_cases": 0}, {"collected_cases": 2}, {"nonpassing_subtests": 1},
                       {"passed_subtests": True}, {"passed_subtests": -1},
                       {"unexpected": 0}):
            path.write_text(json.dumps({**audit, **change}))
            with self.subTest(change=change), self.assertRaises(ValueError):
                policy.validate_subtest_audit(path)

    def test_declared_file_coverage_and_xml_structure(self):
        cases = ('<testcase classname="tests.alpha.Test" name="one"/>'
                 '<testcase classname="beta" name="two"/>')
        summary = 'tests="2" failures="0" errors="0" skipped="0"'
        files = ("tests/alpha.py", "tests/beta.py")
        self.xml.write_text(f"<testsuites><testsuite {summary}>{cases}</testsuite></testsuites>")
        self.assertEqual(policy.validate_junit(self.xml, "offline", "probe", files=files)["passed"], 2)
        for bad in (cases.replace('classname="beta"', 'classname="alpha"'),
                    cases.replace('classname="beta"', 'classname="not_beta"'),
                    cases.replace('classname="beta"', 'classname="beta.alpha"')):
            self.xml.write_text(f"<testsuites><testsuite {summary}>{bad}</testsuite></testsuites>")
            with self.assertRaises(ValueError):
                policy.validate_junit(self.xml, "offline", "probe", files=files)
        self.xml.write_text(f"<testsuites><testsuite {summary}/>{cases}</testsuites>")
        with self.assertRaisesRegex(ValueError, "outside"):
            policy.validate_junit(self.xml, "offline", "probe", files=files)

    def test_duplicate_hook_keys_fail(self):
        path = self.root / "audit.json"
        path.write_text('{"primary_cases":1,"collected_cases":1,"passed_subtests":0,'
                        '"nonpassing_subtests":5,"nonpassing_subtests":0}')
        with self.assertRaisesRegex(ValueError, "duplicate"):
            policy.validate_subtest_audit(path)

    def test_only_known_unsupported_spp_case_may_skip(self):
        allowed = ('<testcase classname="tests.rocm.test_r2o_attention_numerics" '
                   'name="test_alu_backend_dense_reference[dtype1-SPP]">'
                   '<skipped type="pytest.skip" message="SPP is deliberately FP16-only"/>'
                   '</testcase>')
        passing = '<testcase classname="a" name="one"/>'
        self.assertEqual(self.report(passing + allowed, "gfx1030-alu", "attention-alu"),
                         {"passed": 1, "expected_skips": 1, "selected": 2})
        for cases, profile, suite in (
            (allowed, "gfx1030-alu", "attention-alu"),
            (passing + allowed, "gfx1030-core", "attention"),
            (passing + allowed.replace("SPP]", "DEC]"), "gfx1030-alu", "attention-alu"),
            (passing + allowed.replace("pytest.skip", "pytest.xfail"), "gfx1030-alu", "attention-alu"),
        ):
            with self.subTest(profile=profile, suite=suite), self.assertRaises(ValueError):
                self.report(cases, profile, suite)

    def test_unclassified_or_missing_tests_fail_inventory(self):
        declared = {path for suites in policy.PROFILES.values() for _, paths, _ in suites
                    for path in paths}
        for name in declared:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        self.assertEqual(set(policy.inventory(self.root)), declared)
        extra = self.root / "tests/test_r2o_new.py"
        extra.touch()
        with self.assertRaisesRegex(ValueError, "unclassified"):
            policy.inventory(self.root)
        extra.unlink()
        (self.root / sorted(declared)[0]).unlink()
        with self.assertRaisesRegex(ValueError, "missing"):
            policy.inventory(self.root)

    def test_committed_inventory_is_complete(self):
        self.assertIn("tests/standalone_tests/test_r2o_ci_policy.py", policy.inventory(ROOT))
        self.assertIn("tests/rocm/test_r2o_triton_selection_gpu.py", policy.inventory(ROOT))

    def test_workflow_trust_boundary(self):
        path = self.workflows / "r2o-cpu.yml"
        path.write_text(WORKFLOW)
        self.assertEqual(policy.validate_workflows(self.root), WORKFLOW_NAMES)
        mutations = (
            ("contents: read", "contents: write"),
            ("ubuntu-24.04", "self-hosted"),
            ("pull_request:", "pull_request_target:"),
            ("actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1", "actions/checkout@v7"),
            ("persist-credentials: false", "persist-credentials: true"),
            ("fetch-depth: ${{ github.ref == 'refs/heads/main' && '0' || '1' }}", "fetch-depth: 1"),
            ("      - name: Reproduce exact committed source tree from pinned upstream base", "      - name: Reproduce exact committed source tree from pinned upstream base\n        continue-on-error: true"),
            ("branches: [main]", "branches: [other]"),
            ("    timeout-minutes: 20", "    timeout-minutes: 20\n    continue-on-error: true"),
            ("    if: github.event_name == 'pull_request' || github.ref == 'refs/heads/main'", "    if: false"),
            ("          /usr/bin/python3 -I -B tools/run_r2o_ci.py --check", "          true"),
            ("          /usr/bin/python3 -I -B tools/run_r2o_ci.py --profile offline", "          true # /usr/bin/python3 -I -B tools/run_r2o_ci.py --profile offline"),
            ("      - name: Validate workflow policy and execute all dependency-light regressions", "      - name: Validate workflow policy and execute all dependency-light regressions\n        if: false"),
            ("        if: github.ref == 'refs/heads/main'", "        if: always()"),
            ("actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9", "actions/upload-artifact@v7"),
            ("/r2o-evidence-${{ github.run_id }}-${{ github.run_attempt }}", "/r2o-cpu-${{ github.run_id }}-${{ github.run_attempt }}"),
            ("if-no-files-found: error", "if-no-files-found: ignore"),
            ("include-hidden-files: false", "include-hidden-files: true"),
            ("retention-days: 30", "retention-days: 90"),
            ("contents: read", "contents: read\n  contents: write"),
            ("  workflow_dispatch:\n", ""),
            ("  push:\n    branches: [main]\n", ""),
            ("          test \"$(id -u)\" != 0", "          echo ${{ secrets.API_KEY }}"),
            ("    runs-on: ubuntu-24.04", "    runs-on: ubuntu-24.04\n    environment: production"),
        )
        for original, replacement in mutations:
            with self.subTest(original=original):
                self.assertIn(original, WORKFLOW)
                path.write_text(WORKFLOW.replace(original, replacement))
                with self.assertRaises(ValueError):
                    policy.validate_workflows(self.root)
        path.write_text(WORKFLOW + "\n# Comment-only changes are harmless.\n")
        self.assertEqual(policy.validate_workflows(self.root), WORKFLOW_NAMES)
        path.rename(self.workflows / "upstream.yml")
        with self.assertRaisesRegex(ValueError, "unreviewed"):
            policy.validate_workflows(self.root)

    def test_audit_workflow_trust_boundary(self):
        (self.workflows / "r2o-cpu.yml").write_text(WORKFLOW)
        path = self.workflows / "r2o-source-audit.yml"
        self.assertEqual(policy.validate_workflows(self.root), WORKFLOW_NAMES)
        for old, new in (
            ("contents: read", "contents: write"),
            ("ubuntu-24.04", "self-hosted"),
            ("fetch-depth: 0", "fetch-depth: 1"),
            ("R2O_PRIVATE_REPOSITORY: ${{ github.event.repository.private }}", "R2O_PRIVATE_REPOSITORY: true"),
            ("persist-credentials: false", "persist-credentials: true"),
            ("sha256sum --check --status", "true"),
            ("workflow_dispatch:", "pull_request:"),
            ("path: ${{ runner.temp }}/r2o-source-audit.json", "path: ${{ runner.temp }}"),
        ):
            with self.subTest(old=old):
                self.assertIn(old, AUDIT_WORKFLOW)
                path.write_text(AUDIT_WORKFLOW.replace(old, new))
                with self.assertRaises(ValueError):
                    policy.validate_workflows(self.root)

    def test_dependency_workflow_trust_boundary(self):
        (self.workflows / "r2o-cpu.yml").write_text(WORKFLOW)
        path = self.workflows / "r2o-dependency-inventory.yml"
        for old, new in (
            ("contents: read", "contents: write"),
            ("ubuntu-24.04", "self-hosted"),
            ("persist-credentials: false", "persist-credentials: true"),
            ("workflow_dispatch:", "pull_request:"),
            ("python3-packaging python3-pip", "python3-packaging python3-pip curl"),
            ("${{ runner.temp }}/r2o-dependency-supplemental.json", "${{ runner.temp }}/"),
            ("${{ runner.temp }}/r2o-dependency-screen.json", "${{ runner.temp }}/"),
        ):
            with self.subTest(old=old):
                self.assertIn(old, DEPENDENCY_WORKFLOW)
                path.write_text(DEPENDENCY_WORKFLOW.replace(old, new))
                with self.assertRaises(ValueError):
                    policy.validate_workflows(self.root)

    def test_source_catalog_private_boundary(self):
        path = self.workflows / "r2o-source-catalog.yml"
        for old, new in (
            ("contents: read", "contents: write"),
            ("if: github.event.repository.private == true", "if: always()"),
            ("R2O_PRIVATE_REPOSITORY: ${{ github.event.repository.private }}",
             "R2O_PRIVATE_REPOSITORY: true"),
            ("persist-credentials: false", "persist-credentials: true"),
            ("ad92bd3ec1b94a3df01d4d0aec199afa9c42b72e86da436ff5f837914d32706b", "0" * 64),
            ("path: ${{ runner.temp }}/r2o-source-catalog/source-catalog-summary.json",
             "path: ${{ runner.temp }}/r2o-source-catalog"),
        ):
            with self.subTest(old=old):
                self.assertIn(old, SOURCE_CATALOG_WORKFLOW)
                path.write_text(SOURCE_CATALOG_WORKFLOW.replace(old, new))
                with self.assertRaises(ValueError):
                    policy.validate_workflows(self.root)

    def test_historical_assets_private_readonly_boundary(self):
        path = self.workflows / "r2o-historical-assets.yml"
        for old, new in (
            ("contents: read", "contents: write"),
            ("github.ref == 'refs/heads/main' && github.event.repository.private == true",
             "github.ref == 'refs/heads/main'"),
            ("persist-credentials: false", "persist-credentials: true"),
            ("sha256sum --check --status", "true"),
            ("retention-days: 7", "retention-days: 90"),
        ):
            with self.subTest(old=old):
                self.assertIn(old, HISTORICAL_ASSETS_WORKFLOW)
                path.write_text(HISTORICAL_ASSETS_WORKFLOW.replace(old, new))
                with self.assertRaises(ValueError):
                    policy.validate_workflows(self.root)

    def test_research_archives_boundary(self):
        path = self.workflows / "r2o-research-archives.yml"
        for old, new in (
            ("actions: read", "actions: write"),
            ("contents: read", "contents: write"),
            ("persist-credentials: false", "persist-credentials: true"),
            ("sha256sum --check --status", "true"),
            ("artifacts/16382421032/zip", "artifacts/1/zip"),
            ("retention-days: 30", "retention-days: 90"),
            ('test "$RUNNER_ENVIRONMENT" = github-hosted', "true"),
            ('test "$GITHUB_REF" = refs/heads/main', "true"),
            ("--one-file-system -- /usr/local/lib/android/sdk/ndk",
             "--one-file-system -- /usr/local/lib/android/sdk"),
            ("realpath -e -- /usr/local/lib/android/sdk/ndk", "echo /usr/local/lib/android/sdk/ndk"),
            ("timeout-minutes: 60", "timeout-minutes: 360"),
        ):
            with self.subTest(old=old):
                self.assertIn(old, RESEARCH_ARCHIVES_WORKFLOW)
                path.write_text(RESEARCH_ARCHIVES_WORKFLOW.replace(old, new))
                with self.assertRaises(ValueError):
                    policy.validate_workflows(self.root)

    def test_stage1_independent_evidence_boundary(self):
        path = self.workflows / "r2o-stage1-evidence.yml"
        for old, new in (
            ("actions: read", "actions: write"),
            ("contents: read", "contents: write"),
            ("persist-credentials: false", "persist-credentials: true"),
            ("github.event.repository.private == true", "true"),
            ("artifacts/16551425323/zip", "artifacts/1/zip"),
            ("sha256sum --check --status", "true"),
            ("acdbe66db1f628052951386ee7bd2a542e8e151f", "0" * 40),
            ("retention-days: 30", "retention-days: 90"),
        ):
            with self.subTest(old=old):
                self.assertIn(old, STAGE1_EVIDENCE_WORKFLOW)
                path.write_text(STAGE1_EVIDENCE_WORKFLOW.replace(old, new))
                with self.assertRaises(ValueError):
                    policy.validate_workflows(self.root)

    def test_public_stage1_input_boundary(self):
        path = self.workflows / "r2o-stage1-public-input.yml"
        for old, new in (
            ("contents: read", "contents: write"),
            ("github.event.repository.private == false", "true"),
            ("persist-credentials: false", "persist-credentials: true"),
            ("workflow_dispatch:", "pull_request:"),
            ('> "$scratch/private.log" 2>&1', ""),
            ("path: ${{ runner.temp }}/r2o-public-baseline-summary.json", "path: ${{ runner.temp }}"),
            ("retention-days: 30", "retention-days: 90"),
        ):
            with self.subTest(old=old):
                self.assertIn(old, PUBLIC_INPUT_WORKFLOW)
                path.write_text(PUBLIC_INPUT_WORKFLOW.replace(old, new))
                with self.assertRaises(ValueError):
                    policy.validate_workflows(self.root)

    def test_public_stage1_candidate_boundary(self):
        path = self.workflows / "r2o-stage1-public-candidate.yml"
        for old, new in (
            ("contents: read", "contents: write"),
            ("github.event.repository.private == false", "true"),
            ("persist-credentials: false", "persist-credentials: true"),
            ("workflow_dispatch:", "pull_request:"),
            ('> "$scratch/private.log" 2>&1', ""),
            ('sudo rm -rf --one-file-system -- "$target"', "sudo rm -rf /usr"),
            ('test "$RUNNER_ENVIRONMENT" = github-hosted', "true"),
            ('test "$(realpath -e -- "$target")" = "$target"', "true"),
            ("path: ${{ runner.temp }}/r2o-public-candidate-summary.json", "path: ${{ runner.temp }}"),
            ("retention-days: 30", "retention-days: 90"),
        ):
            with self.subTest(old=old):
                self.assertIn(old, PUBLIC_CANDIDATE_WORKFLOW)
                path.write_text(PUBLIC_CANDIDATE_WORKFLOW.replace(old, new))
                with self.assertRaises(ValueError):
                    policy.validate_workflows(self.root)

    def test_committed_workflow_contract(self):
        self.assertEqual(policy.validate_workflows(ROOT), WORKFLOW_NAMES)

    def test_legacy_native_experiment_not_required_for_serving(self):
        qr_selection = policy.PROFILES["gfx1030-qr"][0][2]
        legacy_selection = policy.PROFILES["experimental-legacy-ar"][0][2]
        self.assertEqual(qr_selection, "not " + legacy_selection)
        self.assertIn("gfx90a", policy.ARCHES["architecture-model"])
        self.assertNotIn("gfx90a", policy.ARCHES["cdna-qr"])


if __name__ == "__main__":
    unittest.main()
