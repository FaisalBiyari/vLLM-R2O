# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise sanitized CPU evidence export with synthetic pytest reports."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
with patch.object(sys, "path", [str(ROOT / "tools"), *sys.path]):
    spec = importlib.util.spec_from_file_location(
        "r2o_ci_evidence", ROOT / "tools/r2o_ci_evidence.py")
    evidence = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evidence)

REVISION = "a" * 40
TREE = "b" * 40
PRIVATE = "fixture-private-text-must-not-escape"


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "raw"
        self.source.mkdir()
        self.output = self.root / "clean"
        self.summary = {"profile": "offline", "status": "PASS",
                        "revision": REVISION, "tree": TREE,
                        "python": PRIVATE, "suites": []}
        for name, files, selection in evidence.OFFLINE:
            suite = ET.Element("testsuite", name=PRIVATE, hostname=PRIVATE,
                               tests=str(len(files)), failures="0", errors="0", skipped="0")
            for index, file in enumerate(files):
                case = ET.SubElement(suite, "testcase", classname=Path(file).stem + "." + PRIVATE,
                                     name=f"{PRIVATE}-{index}")
                ET.SubElement(case, "system-out").text = PRIVATE
            ET.ElementTree(suite).write(self.source / (name + ".xml"))
            (self.source / (name + ".subtests.json")).write_text(json.dumps(
                {"primary_cases": len(files), "collected_cases": len(files), "passed_subtests": 0, "nonpassing_subtests": 0}))
            self.summary["suites"].append({"suite": name, "files": list(files),
                                           "selection": selection, "passed": len(files),
                                           "selected": len(files), "expected_skips": 0,
                                           "passed_subtests": 0,
                                           "arbitrary": PRIVATE})
        self.write_summary()

    def write_summary(self):
        (self.source / "summary.json").write_text(json.dumps(self.summary))

    def export(self):
        return evidence.export_evidence(self.source, self.output, REVISION, TREE)

    def test_allowlisted_export_retains_counts_without_raw_strings(self):
        result = self.export()
        self.assertEqual(result["total_passed"], sum(len(files) for _, files, _ in evidence.OFFLINE))
        self.assertEqual(result["revision"], REVISION)
        self.assertEqual(result["tree"], TREE)
        self.assertEqual(len(list(self.output.iterdir())), len(evidence.OFFLINE) + 1)
        for path in self.output.iterdir():
            self.assertNotIn(PRIVATE, path.read_text())
            if path.suffix == ".xml":
                xml = ET.parse(path).getroot()
                self.assertEqual(len(xml.findall("testcase")),
                                 len(dict((name, files) for name, files, _ in evidence.OFFLINE)[path.stem]))
                self.assertEqual(xml.find("testcase").get("name"), "case-00001")
                self.assertIsNone(xml.find(".//system-out"))

    def test_real_isolated_cli(self):
        command = [sys.executable, "-I", "-B", str(ROOT / "tools/r2o_ci_evidence.py"),
                   "--input", str(self.source), "--output", str(self.output),
                   "--revision", REVISION, "--tree", TREE]
        result = subprocess.run(command, cwd=self.root, capture_output=True,
                                text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = json.loads((self.output / "summary.json").read_text())
        self.assertEqual(summary["total_passed"], sum(len(files) for _, files, _ in evidence.OFFLINE))
        command[command.index("--output") + 1] = str(self.root / "rejected")
        self.summary["status"] = PRIVATE
        self.write_summary()
        result = subprocess.run(command, cwd=self.root, capture_output=True,
                                text=True, timeout=30)
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn(PRIVATE, result.stdout + result.stderr)
        self.assertFalse((self.root / "rejected").exists())

    def test_subtest_audit_retains_separate_counts_and_rejects_tampering(self):
        name = evidence.OFFLINE[0][0]
        path = self.source / (name + ".xml")
        xml = ET.parse(path)
        n = len(evidence.OFFLINE[0][1])
        xml.getroot().set("tests", str(n + 3))
        xml.write(path)
        audit_path = self.source / (name + ".subtests.json")
        audit = {"primary_cases": n, "collected_cases": n, "passed_subtests": 3, "nonpassing_subtests": 0}
        audit_path.write_text(json.dumps(audit))
        self.summary["suites"][0]["passed_subtests"] = 2
        self.write_summary()
        with self.assertRaises(ValueError):
            self.export()
        self.assertFalse(self.output.exists())
        self.summary["suites"][0]["passed_subtests"] = 3
        self.write_summary()
        result = self.export()
        self.assertEqual(result["total_passed_subtests"], 3)
        self.assertEqual(result["total_passed"], sum(len(files) for _, files, _ in evidence.OFFLINE))

    def test_rejects_unmatched_or_failed_summary(self):
        for key, value in (("revision", "c" * 40), ("tree", "c" * 40),
                           ("status", "FAIL"), ("profile", "runtime-policy")):
            previous = self.summary[key]
            with self.subTest(key=key):
                self.summary[key] = value
                self.write_summary()
                with self.assertRaises(ValueError):
                    self.export()
                self.assertFalse(self.output.exists())
            self.summary[key] = previous

    def test_rejects_missing_or_inconsistent_suite(self):
        record = self.summary["suites"].pop()
        self.write_summary()
        with self.assertRaises(ValueError):
            self.export()
        self.summary["suites"].append(record)
        record["passed"] = 0
        self.write_summary()
        with self.assertRaises(ValueError):
            self.export()
        self.assertFalse(self.output.exists())

    def test_rejects_nonpassing_or_missing_raw_junit(self):
        path = self.source / (evidence.OFFLINE[-1][0] + ".xml")
        path.write_text('<testsuite><testcase classname="a" name="b">'
                        '<skipped/></testcase></testsuite>')
        with self.assertRaises(ValueError):
            self.export()
        path.unlink()
        with self.assertRaises(ValueError):
            self.export()
        self.assertFalse(self.output.exists())

    def test_rejects_symlink_and_existing_destination(self):
        path = self.source / (evidence.OFFLINE[-1][0] + ".xml")
        target = self.root / "target.xml"
        path.rename(target)
        path.symlink_to(target)
        with self.assertRaises(ValueError):
            self.export()
        path.unlink()
        target.rename(path)
        self.output.mkdir()
        with self.assertRaises(ValueError):
            self.export()


if __name__ == "__main__":
    unittest.main()
