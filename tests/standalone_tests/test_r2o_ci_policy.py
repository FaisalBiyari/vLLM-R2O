# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for the release-gate policy, with synthetic reports."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("r2o_ci_policy", ROOT / "tools/r2o_ci_policy.py")
policy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(policy)

CHECKOUT = "actions/checkout@" + "a" * 40
WORKFLOW = f"""name: R2O fixture
on:
  push:
    branches: [main]
  pull_request:
    branches: [main]
  workflow_dispatch:
permissions:
  contents: read
jobs:
  test:
    runs-on: ubuntu-24.04
    steps:
      - uses: {CHECKOUT}
        with:
          persist-credentials: false
      - run: python3 test.py
"""


class PolicyTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.xml = self.root / "junit.xml"
        self.workflows = self.root / ".github/workflows"
        self.workflows.mkdir(parents=True)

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
        path = self.workflows / "r2o-test.yml"
        path.write_text(WORKFLOW)
        self.assertEqual(policy.validate_workflows(self.root), ["r2o-test.yml"])
        mutations = (
            WORKFLOW.replace("contents: read", "contents: write"),
            WORKFLOW.replace("ubuntu-24.04", "self-hosted"),
            WORKFLOW.replace("pull_request:", "pull_request_target:"),
            WORKFLOW.replace(CHECKOUT, "actions/checkout@v4"),
            WORKFLOW.replace("persist-credentials: false", "persist-credentials: true"),
            WORKFLOW.replace("branches: [main]", "branches: [other]"),
            WORKFLOW.replace("python3 test.py", "echo $" + "{{ github.event.issue.title }}"),
            WORKFLOW.replace("python3 test.py", "echo $" + "{{ secrets.API_KEY }}"),
            WORKFLOW.replace("runs-on: ubuntu-24.04", "runs-on: ubuntu-24.04\n    environment: production"),
            WORKFLOW.replace("contents: read", "contents: read\n  contents: write"),
        )
        for value in mutations:
            with self.subTest(value=value), self.assertRaises(ValueError):
                path.write_text(value)
                policy.validate_workflows(self.root)
        path.write_text(WORKFLOW)
        path.rename(self.workflows / "upstream.yml")
        with self.assertRaisesRegex(ValueError, "unreviewed"):
            policy.validate_workflows(self.root)

    def test_legacy_native_experiment_not_required_for_serving(self):
        qr_selection = policy.PROFILES["gfx1030-qr"][0][2]
        legacy_selection = policy.PROFILES["experimental-legacy-ar"][0][2]
        self.assertEqual(qr_selection, "not " + legacy_selection)
        self.assertIn("gfx90a", policy.ARCHES["architecture-model"])
        self.assertNotIn("gfx90a", policy.ARCHES["cdna-qr"])


if __name__ == "__main__":
    unittest.main()
