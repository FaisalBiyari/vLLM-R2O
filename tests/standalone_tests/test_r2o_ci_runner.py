# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the qualification runner with actual pytest and Git subprocesses."""

import importlib.util
import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("run_r2o_ci", ROOT / "tools/run_r2o_ci.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class RunnerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="r2o-ci-probe-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "pyproject.toml").write_text("[tool.pytest.ini_options]\n")
        self.probe = self.root / "test_probe.py"
        self.report = self.root / "report"
        self.report.mkdir()

    def run_probe(self, source, expression=""):
        self.probe.write_text(source)
        report = Path(tempfile.mkdtemp(prefix="suite-", dir=self.report))
        return runner.run_suite("offline", ("probe", ("test_probe.py",), expression),
                                self.root, report, runner.clean_env())

    def test_real_pytest_report_and_explicit_selection(self):
        source = """import pytest
@pytest.mark.parametrize("backend", ["quick", "custom"])
def test_collectives_against_rccl_and_fp64(backend):
    assert backend == "quick"
"""
        result = self.run_probe(source, "not test_collectives_against_rccl_and_fp64[custom]")
        self.assertEqual(result["passed"], 1)
        self.assertEqual(result["selected"], 1)
        self.assertEqual(result["expected_skips"], 0)

    def test_real_unittest_subtests_are_audited_without_count_inference(self):
        source = """import unittest
class Probe(unittest.TestCase):
    def test_values(self):
        for value in (1, 2, 3):
            with self.subTest(value=value):
                self.assertGreater(value, 0)
"""
        result = self.run_probe(source)
        self.assertEqual(result["passed"], 1)
        self.assertEqual(result["selected"], 1)
        # Pytest 7/8 aggregate subtests; pytest 9 reports them separately.
        self.assertIn(result["passed_subtests"], (0, 3))
        with self.assertRaises(ValueError):
            self.run_probe(source.replace("self.assertGreater(value, 0)",
                                          "self.assertGreater(value, 1)"))

    def test_successful_pytest_exit_cannot_hide_unexecuted_cases(self):
        source = """import pytest
def test_first(): pass
def test_second(): pytest.exit("stop", returncode=0)
def test_third(): raise AssertionError("not executed")
"""
        with self.assertRaisesRegex(ValueError, "exit status"):
            self.run_probe(source)

    def test_skips_and_xfails_are_not_success(self):
        for statement in ("pytest.skip('hardware missing')", "pytest.xfail('known failure')"):
            source = "import pytest\ndef test_probe():\n    " + statement + "\n"
            with self.subTest(statement=statement), self.assertRaisesRegex(ValueError, "skip/xfail"):
                self.run_probe(source)

    def test_xpass_and_no_collection_are_failures(self):
        for source in ("import pytest\n@pytest.mark.xfail\ndef test_probe(): pass\n",
                       "def helper(): pass\n"):
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, "exit status"):
                self.run_probe(source)

    def test_qualification_environment_isolated_from_operator_tuning_and_secrets(self):
        with patch.dict(os.environ, {
            "VLLM_ROCM_GFX1030_QUICK_REDUCE": "1",
            "ALU_FORCE": "1", "R2O_TEST_COLLECTIVES": "1",
            "HF_TOKEN": "not-a-real-token", "GH_TOKEN": "not-a-real-token",
            "PYTHONPATH": "/unreviewed", "PYTEST_ADDOPTS": "-k nothing",
            "NCCL_P2P_DISABLE": "1", "RAY_ADDRESS": "remote:1234",
            "ROCR_VISIBLE_DEVICES": "2,3",
        }, clear=True):
            env = runner.clean_env()
        for name in ("VLLM_ROCM_GFX1030_QUICK_REDUCE", "ALU_FORCE",
                     "R2O_TEST_COLLECTIVES", "HF_TOKEN", "GH_TOKEN",
                     "PYTHONPATH", "PYTEST_ADDOPTS", "NCCL_P2P_DISABLE"):
            self.assertNotIn(name, env)
        self.assertEqual(env["ROCR_VISIBLE_DEVICES"], "2,3")
        self.assertEqual(env["RAY_ADDRESS"], "local")
        self.assertEqual(env["HF_HUB_OFFLINE"], "1")
        self.assertEqual(env["VLLM_HOST_IP"], "127.0.0.1")

    def test_git_archive_stages_committed_tests_not_source_package(self):
        (self.root / "tests").mkdir()
        (self.root / "tests/test_fixture.py").write_text("def test_ok(): pass\n")
        (self.root / "vllm").mkdir()
        (self.root / "vllm/__init__.py").write_text("raise RuntimeError('source shadow')\n")
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        subprocess.run(["git", "-C", str(self.root), "add", "tests", "vllm", "pyproject.toml"],
                       check=True)
        subprocess.run(["git", "-C", str(self.root), "-c", "user.name=R2O fixture",
                        "-c", "user.email=r2o-fixture@example.invalid", "-c", "commit.gpgsign=false",
                        "commit", "-qm", "fixture"], check=True)
        revision = subprocess.check_output(["git", "-C", str(self.root), "rev-parse", "HEAD"],
                                           text=True).strip()
        (self.root / "tests/test_fixture.py").write_text("changed after commit")
        stage = self.root / "stage"
        stage.mkdir()
        with patch.object(runner, "ROOT", self.root):
            runner.stage_tests(stage, revision)
        self.assertEqual((stage / "tests/test_fixture.py").read_text(), "def test_ok(): pass\n")
        self.assertFalse((stage / "vllm").exists())

    def test_architecture_model_group_matches_fixture_geometry(self):
        self.assertEqual(runner.architecture_model_tp(None, 1), 1)
        self.assertEqual(runner.architecture_model_tp(2, 2), 2)
        for tp, devices in ((None, 2), (1, 2), (2, 1), (2, 4), (4, 4), (8, 8)):
            with self.subTest(tp=tp, devices=devices), self.assertRaisesRegex(ValueError, "TP1 or TP2"):
                runner.architecture_model_tp(tp, devices)

    def test_runtime_identity_binds_manual_cdna_record_to_installed_bytes(self):
        import zipfile
        record = self.root / "record"
        record.mkdir()
        (record / "wheels").mkdir()
        package = self.root / "installed" / "vllm"
        package.mkdir(parents=True)
        rev, tree = "a" * 40, "b" * 40
        version = f"{runner.UPSTREAM_VERSION}+r2o.{runner.R2O_CANDIDATE}.cdna.gfx90a.g{rev[:12]}"
        wheel = record / "wheels" / f"vllm-{version}-cp312-cp312-linux_x86_64.whl"
        files = {"__init__.py": b"fixture\n", "_rocm_C.abi3.so": b"native fixture"}
        with zipfile.ZipFile(wheel, "w") as archive:
            for name, content in files.items():
                archive.writestr("vllm/" + name, content)
                (package / name).write_bytes(content)
        (record / "source-commit.txt").write_text(rev + "\n")
        (record / "source-tree.txt").write_text(tree + "\n")
        lock = record / "dependency-lock.json"
        lock.write_text("{}")
        lock_hash = runner.file_sha(lock)
        (record / "dependency-lock.sha256").write_text(lock_hash + "\n")
        wheel_hash = runner.file_sha(wheel)
        native = runner.file_sha(package / "_rocm_C.abi3.so")
        report = {"schema": 1, "status": "CDNA_BUILD_REVIEWED", "arch": "gfx90a",
                  "reviewer": "fixture", "revision": rev, "tree": tree, "version": version,
                  "lock_sha256": lock_hash, "wheel": wheel.name, "wheel_sha256": wheel_hash,
                  "native_sha256": native}
        abi = record / "qualification-runtime.json"
        abi.write_text(json.dumps(report))
        marker = record / "INSTALL_COMPLETE"
        marker.write_text(f"source={rev}\nlock={lock_hash}\nalu=none\nwheel={wheel_hash}\n"
                          f"native_abi={runner.file_sha(abi)}\n")
        def verify():
            return runner.runtime_record_identity(record, rev, tree, "gfx90a", package, version)
        self.assertEqual(verify()["wheel_sha256"], wheel_hash)
        self.assertEqual(verify()["native_sha256"], native)
        (package / "_rocm_C.abi3.so").write_bytes(b"altered")
        with self.assertRaisesRegex(ValueError, "differs from retained wheel"):
            verify()
        (package / "_rocm_C.abi3.so").write_bytes(files["_rocm_C.abi3.so"])
        (package / "injected.py").write_text("not part of wheel")
        with self.assertRaisesRegex(ValueError, "unexpected installed"):
            verify()
        (package / "injected.py").unlink()
        marker.write_text("not the actual marker")
        with self.assertRaisesRegex(ValueError, "completion marker"):
            verify()

    def test_gpu_architecture_spoof_is_rejected_before_probe(self):
        record = self.root / "record"
        record.mkdir()
        (record / "INSTALL_COMPLETE").touch()
        revision = "a" * 40
        (record / "source-commit.txt").write_text(revision)
        args = SimpleNamespace(runtime_record=str(record), profile="gfx1030-core",
                               arch="gfx1030")
        with patch.object(runner.sys, "prefix", str(self.root / "venv")), \
             patch.object(runner, "run_python") as probe:
            with self.assertRaisesRegex(ValueError, "must not spoof"):
                runner.runtime_preflight(args, self.root, {"HSA_OVERRIDE_GFX_VERSION_0": "10.3.0"},
                                         revision)
            probe.assert_not_called()


class QualificationEvidenceTests(unittest.TestCase):
    def test_matrix_never_substitutes_cdna_or_unqualified_qr(self):
        import r2o_qualification as q
        base = q.matrix([])
        self.assertEqual(base["mi250-model-tp2"]["arch"], "gfx90a")
        self.assertEqual(base["mi250-performance"]["benchmark_tps"], [1, 2, 4, 8])
        self.assertNotIn("w6800x-qr-tp2", base)
        full = q.matrix(["v620", "alu", "gfx1030-qr", "gfx942-qr"])
        self.assertIn("v620-alu", full)
        self.assertEqual(full["w6800x-qr-tp4"]["tp"], 4)
        self.assertNotIn("v620-qr-tp4", full)
        self.assertEqual(full["gfx942-qr-tp2"]["arch"], "gfx942")
        with self.assertRaises(ValueError):
            q.matrix(["alu", "alu"])

    def test_profile_rejects_stale_wrong_arch_and_incomplete_results(self):
        import r2o_qualification as q
        row = q.matrix([])["mi250-model-tp2"]
        report = {"revision": "a" * 40, "tree": "b" * 40, "status": "PASS",
                  "profile": "architecture-model",
                  "runtime": {"source_commit": "a" * 40, "source_tree": "b" * 40,
                              "architecture": "gfx90a", "tp": 2, "devices": ["gfx90a"] * 2,
                              "version": "fixture", "companion_sha256": "none",
                              **dict.fromkeys(("wheel_sha256", "lock_sha256", "abi_record_sha256",
                                  "native_sha256", "installed_package_sha256"), "c" * 64)},
                  "suites": [{"suite": name, "files": list(files), "selection": selection,
                              "passed": 1, "expected_skips": 0, "selected": 1,
                              "passed_subtests": 0}
                             for name, files, selection in q.PROFILES["architecture-model"]]}
        q.check_profile(report, row, "a" * 40, "b" * 40)
        for patch_value in ({"tp": 1}, {"devices": ["gfx1030"] * 2}, {"source_commit": "c" * 40},
                            {"source_tree": "c" * 40}, {"wheel_sha256": ""},
                            {"architecture": "gfx1030"}):
            bad = {**report, "runtime": {**report["runtime"], **patch_value}}
            with self.assertRaises(ValueError):
                q.check_profile(bad, row, "a" * 40, "b" * 40)
        with self.assertRaises(ValueError):
            q.check_profile({**report, "suites": []}, row, "a" * 40, "b" * 40)

    def test_benchmark_rejects_slow_failed_and_missing_runs(self):
        import copy
        import r2o_qualification as q
        row = {"benchmark_tps": [1]}
        cases = {}
        for key in q.benchmark_cases([1]):
            concurrency = 1 if key.endswith("single") else 4
            run = {**dict.fromkeys(q.METRICS, 100), "errors": 0,
                   "requests": concurrency, "completed": concurrency,
                   "generated_tokens": concurrency * 512}
            cases[key] = {"workload_sha256": "a" * 64,
                          "baseline_config_sha256": "b" * 64,
                          "candidate_config_sha256": "c" * 64,
                          "prompt_tokens": 1024 if "-short-" in key else 16384,
                          "output_tokens": 512, "concurrency": concurrency,
                          "baseline": [dict(run) for _ in range(5)],
                          "candidate": [dict(run) for _ in range(5)]}
        report = {"revision": "a" * 40, "tree": "b" * 40, "gate": "probe",
                  "baseline_kind": "stock-upstream", "baseline_revision": q.BASE,
                  **dict.fromkeys(("candidate_wheel_sha256", "candidate_lock_sha256",
                                  "candidate_native_sha256"), "d" * 64),
                  "cases": cases}
        def check(data):
            q.check_benchmarks(data, row, "a" * 40, "b" * 40, "probe")
        check(report)
        for metric, value in (("decode_tok_s", 94), ("ttft_p95_ms", 111),
                              ("peak_vram_bytes", 111), ("errors", 1),
                              ("prefill_tok_s", float("nan")), ("generated_tokens", 1)):
            bad = copy.deepcopy(report)
            for run in bad["cases"]["tp1-short-single"]["candidate"]:
                run[metric] = value
            with self.subTest(metric=metric), self.assertRaises(ValueError):
                check(bad)
        bad = copy.deepcopy(report)
        bad["cases"]["tp1-short-single"]["candidate"].pop()
        with self.assertRaises(ValueError):
            check(bad)
        bad = copy.deepcopy(report)
        del bad["cases"]["tp1-long-load"]
        with self.assertRaises(ValueError):
            check(bad)

    def test_bundle_blocks_missing_failed_and_tampered_evidence(self):
        import r2o_qualification as q
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            file = root / "review.txt"
            file.write_text("synthetic fixture only")
            note = root / "attestation.json"
            note.write_text(json.dumps({"revision": "a" * 40, "tree": "b" * 40,
                                        "gate": "probe", "status": "PASS",
                                        "reviewer": "fixture", "checks": "synthetic"}))
            items = [{"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                     for p in (note, file)]
            index = {"schema": 1, "revision": "a" * 40, "tree": "b" * 40,
                     "scope": [], "gates": {"probe": {"status": "PASS", "evidence": items}}}
            with patch.object(q, "matrix", return_value={"probe": {}}):
                self.assertEqual(q.check_bundle(index, root, "a" * 40, "b" * 40, []), 1)
                index["gates"]["probe"]["status"] = "NOT RUN"
                with self.assertRaises(ValueError):
                    q.check_bundle(index, root, "a" * 40, "b" * 40, [])
                index["gates"]["probe"]["status"] = "PASS"
                index["gates"]["probe"]["evidence"] = items[:1]
                with self.assertRaisesRegex(ValueError, "underlying evidence"):
                    q.check_bundle(index, root, "a" * 40, "b" * 40, [])
                index["gates"]["probe"]["evidence"] = items
                file.write_text("changed")
                with self.assertRaises(ValueError):
                    q.check_bundle(index, root, "a" * 40, "b" * 40, [])
                index["gates"].clear()
                with self.assertRaises(ValueError):
                    q.check_bundle(index, root, "a" * 40, "b" * 40, [])

    def test_isolated_cli_plan(self):
        import sys
        result = subprocess.run([sys.executable, "-I", "-B",
                                 str(ROOT / "tools/r2o_qualification.py"), "plan",
                                 "--scope", "alu"], check=True, capture_output=True, text=True)
        plan = json.loads(result.stdout)
        self.assertIn("w6800x-alu", plan)
        self.assertIn("mi250-model-tp2", plan)

    def test_duplicate_json_keys_rejected(self):
        import r2o_qualification as q
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "duplicate.json"
            path.write_text('{"status":"FAIL","status":"PASS"}')
            with self.assertRaisesRegex(ValueError, "duplicate"):
                q.read_json(path)


if __name__ == "__main__":
    unittest.main()
