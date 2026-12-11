# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline installer contract tests; use only synthetic, nonexecuted wheels."""

import base64
import hashlib
import importlib.util
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile
from email.message import Message
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


lock = load("r2o_install_lock")
checker = load("r2o_check_environment")


class InstallerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="r2o test ")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.wheelhouse = self.root / "wheels"
        self.wheelhouse.mkdir()
        self.policy = {"schema": 1, "profile": lock.PROFILE, "wheels": []}
        for name in sorted(lock.REQUIRED):
            ver = lock.ALL_PINS.get(name, "1.0")
            self.policy["wheels"].append(self.make_wheel(name, ver))

    def make_wheel(self, name, version, metadata_name=None, members=(), tag=None,
                   alter=None):
        distribution = name.replace("-", "_")
        native = name == "alu-attn"
        tag = tag or ("cp312-cp312-linux_x86_64" if native else "py3-none-any")
        file = f"{distribution}-{version}-{tag}.whl"
        path = self.wheelhouse / file
        dist = f"{distribution}-{version}.dist-info"
        pure = "false" if native else "true"
        data = {
            f"{dist}/METADATA":
                f"Metadata-Version: 2.1\nName: {metadata_name or name}\nVersion: {version}\n\n".encode(),
            f"{dist}/WHEEL":
                f"Wheel-Version: 1.0\nRoot-Is-Purelib: {pure}\nTag: {tag}\n".encode(),
        }
        if native:
            header = bytearray(64)
            header[:7] = b"\x7fELF\x02\x01\x01"
            struct.pack_into("<HHI", header, 16, 3, 62, 1)
            data["alu_attn/_C.cpython-312-x86_64-linux-gnu.so"] = bytes(header)
        data.update({member: b"bad" for member in members})
        if alter:
            alter(data, dist)
        records = []
        for member, value in data.items():
            encoded = base64.urlsafe_b64encode(hashlib.sha256(value).digest()).decode().rstrip("=")
            records.append(f"{member},sha256={encoded},{len(value)}")
        data[f"{dist}/RECORD"] = ("\n".join(records + [f"{dist}/RECORD,,"]) + "\n").encode()
        with zipfile.ZipFile(path, "w") as archive:
            for member, value in data.items():
                archive.writestr(member, value)
        return {"name": name, "version": version, "file": file, "sha256": lock.sha256(path)}

    def write_lock(self):
        path = self.root / "manifest.json"
        path.write_text(json.dumps(self.policy))
        return path, lock.sha256(path)

    def test_verified_staging_uses_private_copy_and_exact_hashes(self):
        path, digest = self.write_lock()
        validated = lock.read_lock(path, digest)
        dest = self.root / "staged"
        lock.stage(validated, self.wheelhouse, dest)
        lines = (dest / "requirements.lock").read_text().splitlines()
        self.assertEqual(len(lines), len(lock.REQUIRED))
        for row in self.policy["wheels"]:
            self.assertIn(
                f"{(dest / row['file']).as_uri()} --hash=sha256:{row['sha256']}", lines,
            )
            self.assertEqual(lock.sha256(dest / row["file"]), row["sha256"])
        self.assertEqual(json.loads((dest / "policy.json").read_text()), self.policy)

    def test_manifest_hash_mismatch(self):
        path, _ = self.write_lock()
        with self.assertRaisesRegex(ValueError, "lock SHA-256 mismatch"):
            lock.read_lock(path, "0" * 64)

    def test_duplicate_json_keys(self):
        path = self.root / "bad.json"
        path.write_text('{"schema":1,"schema":1}')
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            lock.read_lock(path, lock.sha256(path))

    def test_invalid_profile_missing_pin_duplicate_and_forbidden(self):
        for change in ("profile", "missing", "pin", "duplicate", "forbidden"):
            with self.subTest(change=change):
                policy = json.loads(json.dumps(self.policy))
                if change == "profile":
                    policy["profile"] = "gfx90a"
                elif change == "missing":
                    policy["wheels"].pop()
                elif change == "pin":
                    next(r for r in policy["wheels"] if r["name"] == "torch")["version"] = "9.9"
                elif change == "duplicate":
                    policy["wheels"].append(policy["wheels"][0])
                else:
                    policy["wheels"].append(self.make_wheel("vllm", "1.0"))
                with self.assertRaises(ValueError):
                    lock.validate_lock(policy)

    def test_reject_unsafe_filenames_and_urls(self):
        for name in ("../a.whl", "/tmp/a.whl", "a b.whl", "a\\b.whl", "a.tar.gz"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                lock.filename(name)
        for url in ("http://example.com/a.whl", "https://user@example.com/a.whl",
                    "https://example.com/a.whl?token=x", "https://example.com/a.whl#x",
                    "https://example.com/ a.whl", "https://example.com/a.whl\n",
                    "https://example.com/%2e%2e%2fa.whl"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                lock.https_wheel(url)
        self.assertEqual(lock.https_wheel("https://example.com/triton-3.8.0%2Bgit.whl"),
                         "triton-3.8.0+git.whl")

    def test_local_tamper_fails_without_remote_fallback(self):
        row = self.policy["wheels"][0]
        row["url"] = "https://example.com/" + row["file"]
        source = self.wheelhouse / row["file"]
        source.write_bytes(b"tampered")
        with patch.object(lock, "fetch") as fetch:
            with self.assertRaisesRegex(ValueError, "wheel SHA-256 mismatch"):
                lock.stage_one(row, source, self.root / row["file"])
            fetch.assert_not_called()

    def test_missing_local_wheel_is_not_resolved_from_an_index(self):
        row = self.policy["wheels"][0]
        source = self.wheelhouse / row["file"]
        source.unlink()
        with self.assertRaisesRegex(ValueError, "locked wheel unavailable"):
            lock.stage_one(row, source, self.root / row["file"])

    def test_remote_fetch_passes_https_only_policy(self):
        target = self.root / "a.whl"
        with patch.object(lock.subprocess, "run") as run:
            lock.fetch("https://example.com/a.whl", target)
        argv = run.call_args.args[0]
        self.assertEqual(argv[:2], ["curl", "-q"])
        for flag in ("--proto", "--proto-redir"):
            self.assertEqual(argv[argv.index(flag) + 1], "=https")
        self.assertNotIn("--insecure", argv)
        self.assertIn("--globoff", argv)

    def test_remote_wheel_bytes_are_verified_after_download(self):
        row = self.policy["wheels"][0]
        row["url"] = "https://example.com/" + row["file"]
        source = self.wheelhouse / row["file"]
        data = source.read_bytes()
        source.unlink()
        with patch.object(lock, "fetch", side_effect=lambda url, dest: dest.write_bytes(data)):
            lock.stage_one(row, source, self.root / row["file"])
        with patch.object(lock, "fetch", side_effect=lambda url, dest: dest.write_bytes(b"bad")):
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                lock.stage_one(row, source, self.root / row["file"])

    def test_reject_symlink_and_wrong_metadata(self):
        row = self.policy["wheels"][0]
        source = self.wheelhouse / row["file"]
        target = self.root / "original.whl"
        source.rename(target)
        source.symlink_to(target)
        with self.assertRaisesRegex(ValueError, "regular file"):
            lock.stage_one(row, source, self.root / row["file"])
        row = self.make_wheel("example", "1.0", metadata_name="different")
        with self.assertRaisesRegex(ValueError, "filename/metadata mismatch"):
            lock.stage_one(row, self.wheelhouse / row["file"], self.root / row["file"])

    def test_unsafe_zip_member(self):
        row = self.make_wheel("example", "1.0", members=("../outside",))
        with self.assertRaisesRegex(ValueError, "unsafe wheel archive member"):
            lock.wheel_metadata(self.wheelhouse / row["file"])

    def test_alu_hash_and_package_identity(self):
        row = self.make_wheel("alu-attn", "1.2.3")
        source = self.wheelhouse / row["file"]
        lock.stage_alu(str(source), row["sha256"], self.root / "alu")
        with self.assertRaisesRegex(ValueError, "ALU wheel SHA-256 mismatch"):
            lock.stage_alu(str(source), "f" * 64, self.root / "bad-alu")
        other = self.policy["wheels"][0]
        with self.assertRaisesRegex(ValueError, "expected an alu_attn wheel"):
            lock.stage_alu(str(self.wheelhouse / other["file"]), other["sha256"],
                           self.root / "wrong-alu")

    def test_wheel_profile_and_internal_tags_are_checked(self):
        for tag in ("cp311-cp311-linux_x86_64", "cp312-cp312-win_amd64",
                    "cp312-cp312-manylinux_2_28_aarch64"):
            with self.subTest(tag=tag):
                row = self.make_wheel("example", "1.0", tag=tag)
                with self.assertRaisesRegex(ValueError, "CPython 3.12 Linux"):
                    lock.wheel_metadata(self.wheelhouse / row["file"])
        for tag in ("cp38-abi3-manylinux2014_x86_64", "py2.py3-none-any",
                    "cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64"):
            row = self.make_wheel("example", "1.0", tag=tag)
            self.assertEqual(lock.wheel_metadata(self.wheelhouse / row["file"]),
                             ("example", "1.0"))
        def alter(data, dist):
            data[dist + "/WHEEL"] = data[dist + "/WHEEL"].replace(
                b"py3-none-any", b"cp311-cp311-linux_x86_64")
        row = self.make_wheel("example", "1.0", alter=alter)
        with self.assertRaisesRegex(ValueError, "WHEEL tags"):
            lock.wheel_metadata(self.wheelhouse / row["file"])

    def test_record_tamper_rejected_even_when_outer_hash_is_approved(self):
        row = self.make_wheel("example", "1.0", members=("example.py",))
        path = self.wheelhouse / row["file"]
        with zipfile.ZipFile(path) as original:
            data = {name: original.read(name) for name in original.namelist()}
        data["example.py"] = b"BAD"
        with zipfile.ZipFile(path, "w") as archive:
            for name, value in data.items():
                archive.writestr(name, value)
        row["sha256"] = lock.sha256(path)
        with self.assertRaisesRegex(ValueError, "RECORD digest mismatch"):
            lock.stage_one(row, path, self.root / row["file"])

    def test_alu_native_identity_rejects_missing_or_wrong_extension(self):
        def alter(data, dist):
            member = next(p for p in data if p.startswith("alu_attn/_C"))
            data[member] = b"x" * 64
        row = self.make_wheel("alu-attn", "1.2.3", alter=alter)
        with self.assertRaisesRegex(ValueError, "ALU extension is not"):
            lock.stage_alu(str(self.wheelhouse / row["file"]), row["sha256"],
                           self.root / "invalid-native")

    def test_manifest_cannot_claim_different_filename_identity(self):
        self.policy["wheels"][0]["file"] = "example-1.0-py3-none-any.whl"
        with self.assertRaisesRegex(ValueError, "locked filename/identity mismatch"):
            lock.validate_lock(self.policy)

    def test_lock_generator_accepts_only_explicit_reviewed_exception(self):
        exception = {"requirement": "triton==" + lock.TORCH_TRITON_REQUIRED,
                     "reason": "Synthetic reviewed rationale"}
        output = self.root / "approved.json"
        lock.create_lock(self.wheelhouse, output, exception=exception)
        self.assertEqual(lock.read_lock(output, lock.sha256(output))["torch_triton_exception"],
                         exception)
        with self.assertRaises(ValueError):
            lock.create_lock(self.wheelhouse, self.root / "bad.json",
                             exception={"requirement": "torch==1", "reason": "Invalid rationale"})
        self.assertFalse((self.root / "bad.json").exists())

    def test_exact_vendor_device_closure_is_required(self):
        from copy import deepcopy
        lock.validate_lock(self.policy)
        for name in (*lock.SDK_PINS, "rocm-bootstrap"):
            missing = deepcopy(self.policy)
            missing["wheels"] = [row for row in missing["wheels"] if row["name"] != name]
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "missing required"):
                lock.validate_lock(missing)
        for name in lock.SDK_PINS:
            altered = deepcopy(self.policy)
            row = next(row for row in altered["wheels"] if row["name"] == name)
            row.update(version="1.0", file=row["file"].replace(lock.SDK_PINS[name], "1.0"))
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "profile requires"):
                lock.validate_lock(altered)
        for name in ("rocm-sdk-device-gfx90a", "amd-torch-device-gfx942",
                     "amd-torchvision-device-gfx1100"):
            altered = deepcopy(self.policy)
            altered["wheels"].append(self.make_wheel(name, "1.0"))
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "foreign"):
                lock.validate_lock(altered)

    def test_only_observed_triton_mismatch_is_eligible_for_review(self):
        from copy import deepcopy
        for raw in ("triton>=3.8", "triton==3.7.0", "triton",
                    "triton[foo]==3.8.0+git669b31ac.rocm10.1.0",
                    "triton==3.8.0+git669b31ac.rocm10.1.0; python_version>'3'",
                    "triton @ https://example.invalid/triton.whl"):
            altered = deepcopy(self.policy)
            altered["torch_triton_exception"] = {"requirement": raw,
                                                  "reason": "Synthetic review only"}
            with self.subTest(raw=raw), self.assertRaisesRegex(ValueError, "observed exact"):
                lock.validate_lock(altered)
        self.assertEqual(lock.PINS["triton"], "3.8.0+git669b31ac.rocm10.0.0")

    def test_wheelhouse_metadata_closure_does_not_import_wheel(self):
        row = self.make_wheel("example", "1.0",
                              members=("example.py",),
                              alter=lambda data, dist: data.__setitem__(
                                  dist + "/METADATA",
                                  b"Metadata-Version: 2.1\nName: example\nVersion: 1.0\nRequires-Dist: missing-package==1.0\n\n"))
        policy = {"wheels": [row]}
        distributions = checker.wheelhouse_distributions(policy, self.wheelhouse)
        with self.assertRaisesRegex(ValueError, "missing missing-package"):
            checker.check(policy, distributions, [])
        (self.wheelhouse / row["file"]).write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "wheelhouse digest mismatch"):
            checker.wheelhouse_distributions(policy, self.wheelhouse)

    def test_lock_generator_never_overwrites_reviewed_manifest(self):
        path = self.root / "generated.json"
        lock.create_lock(self.wheelhouse, path)
        self.assertEqual(lock.read_lock(path, lock.sha256(path)), self.policy)
        with self.assertRaises(FileExistsError):
            lock.create_lock(self.wheelhouse, path)

    def test_pip_consumes_exact_staged_file_uri_and_refuses_tampering(self):
        # A real synthetic wheel, never imported. Exercise pip's independent
        # hash check, including spaces in the staging path and a local version.
        if importlib.util.find_spec("pip") is None:
            self.skipTest("host pip unavailable for offline wheel integration")
        name, version = "r2o-probe", "1.0+locked"
        info = "r2o_probe-1.0+locked.dist-info"
        file = "r2o_probe-1.0+locked-py3-none-any.whl"
        members = {
            "r2o_probe.py": b"raise RuntimeError('test wheel must not be imported')\n",
            f"{info}/METADATA": b"Metadata-Version: 2.1\nName: r2o-probe\nVersion: 1.0+locked\n\n",
            f"{info}/WHEEL": b"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        }
        records = []
        for member, data in members.items():
            encoded = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
            records.append(f"{member},sha256={encoded},{len(data)}")
        members[f"{info}/RECORD"] = ("\n".join(records + [f"{info}/RECORD,,"]) + "\n").encode()
        source = self.wheelhouse / file
        with zipfile.ZipFile(source, "w") as archive:
            for member, data in members.items():
                archive.writestr(member, data)
        row = {"name": name, "version": version, "file": file, "sha256": lock.sha256(source)}
        destination = self.root / "private staged wheels"
        lock.stage({"wheels": [row]}, self.wheelhouse, destination)

        def install(target):
            env = self.installer_env()
            env["PIP_CONFIG_FILE"] = os.devnull
            return subprocess.run([
                sys.executable, "-I", "-m", "pip", "--isolated", "install",
                "--no-index", "--no-deps", "--require-hashes", "--only-binary=:all:",
                "--no-cache-dir", "--disable-pip-version-check",
                "--target", str(target), "-r", str(destination / "requirements.lock"),
            ], env=env, capture_output=True, text=True, timeout=30)

        target = self.root / "installed"
        success = install(target)
        self.assertEqual(success.returncode, 0, success.stderr)
        self.assertEqual((target / "r2o_probe.py").read_bytes(), members["r2o_probe.py"])
        from importlib.metadata import distributions
        checker.check_origins([row], list(distributions(path=[str(target)])))
        with (destination / file).open("ab") as stream:
            stream.write(b"tampered")
        other = self.root / "rejected"
        rejected = install(other)
        self.assertNotEqual(rejected.returncode, 0)
        self.assertIn("HASHES", rejected.stderr.upper())
        self.assertFalse((other / "r2o_probe.py").exists())

    def test_lock_generator_records_reviewed_urls_without_fetching(self):
        row = self.policy["wheels"][0]
        url = "https://example.com/" + row["file"]
        output = self.root / "published.json"
        with patch.object(lock, "fetch") as fetch:
            lock.create_lock(self.wheelhouse, output, {row["file"]: url})
            fetch.assert_not_called()
        actual = lock.read_lock(output, lock.sha256(output))
        self.assertEqual(actual["wheels"][0]["url"], url)
        self.assertEqual(actual["wheels"][0]["sha256"], row["sha256"])
        for urls in ({"absent.whl": url}, {row["file"]: "http://example.com/" + row["file"]},
                     {row["file"]: "https://example.com/wrong.whl"}):
            with self.subTest(urls=urls), self.assertRaises(ValueError):
                lock.create_lock(self.wheelhouse, self.root / "bad.json", urls)
        self.assertFalse((self.root / "bad.json").exists())

    def test_cli_rejects_missing_values_and_untrusted_companion(self):
        for args, message in [
            (["--venv"], "requires a value"),
            (["--check-only", "--max-jobs", "0"], "max-jobs"),
            (["--check-only", "--lock", "example"], "lock-sha256"),
            (["--check-only", "--alu-wheel", "https://example.com/a.whl"], "alu-sha256"),
            (["--check-only", "--skip-alu", "--alu-sha256", "0" * 64], "conflicts"),
        ]:
            with self.subTest(args=args):
                result = subprocess.run(["bash", str(ROOT / "install-r2o.sh"), *args],
                                        env=self.installer_env(), capture_output=True, text=True, timeout=10)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)

    def test_shell_syntax_and_retired_docker(self):
        for relative in ("install-r2o.sh", "verify-r2o.sh", "docker-r2o/build.sh",
                         "docker-r2o/quickreduce_build.sh"):
            subprocess.run(["bash", "-n", str(ROOT / relative)], check=True)
        for relative in ("docker-r2o/build.sh", "docker-r2o/quickreduce_build.sh"):
            result = subprocess.run(["bash", str(ROOT / relative)],
                                    capture_output=True, text=True, timeout=5)
            self.assertEqual(result.returncode, 2)
            self.assertIn("retired", result.stderr)
        self.assertIn('FROM scratch\nRUN ["/R2O_DOCKER_RETIRED_SEE_README"]',
                      (ROOT / "docker-r2o/Dockerfile").read_text())

    def make_checkout(self):
        checkout = self.root / "checkout"
        checkout.mkdir()
        (checkout / "tools").mkdir()
        for relative in ("install-r2o.sh", "tools/r2o_install_lock.py"):
            shutil.copyfile(ROOT / relative, checkout / relative)
        def git(*args):
            subprocess.run(["git", "-C", str(checkout), *args], check=True,
                           capture_output=True, text=True)
        git("init")
        git("add", ".")
        git("-c", "user.name=R2O tests", "-c", "user.email=tests@example.invalid",
            "-c", "commit.gpgsign=false", "commit", "-m", "test checkout")
        return checkout, git

    def installer_env(self):
        # Do not inherit a workstation's own approved lock or venv settings.
        env = os.environ.copy()
        for key in ("R2O_INSTALL_LOCK", "R2O_INSTALL_LOCK_SHA256", "R2O_WHEELHOUSE",
                    "R2O_PYTHON", "ALU_WHEEL", "ALU_WHEEL_SHA256", "VENV", "MAX_JOBS"):
            env.pop(key, None)
        return env

    def test_default_manifest_must_be_committed_and_keeps_one_command(self):
        if sys.implementation.name != "cpython" or sys.version_info[:2] < (3, 12):
            self.skipTest("artifact preflight requires CPython 3.12 or newer")
        checkout, git = self.make_checkout()
        env = self.installer_env()
        # Exercise default manifest and wheelhouse paths, even when invoked
        # from outside the checkout. No external lock/hash flags are needed.
        args = ["bash", str(checkout / "install-r2o.sh"), "--check-only",
                "--python", sys.executable]

        def invoke():
            return subprocess.run(args, cwd=self.root, env=env, capture_output=True,
                                  text=True, timeout=30)

        requirements = checkout / "requirements"
        requirements.mkdir()
        manifest = requirements / "r2o-install-lock.json"
        manifest.write_text(json.dumps(self.policy))
        shutil.copytree(self.wheelhouse, requirements / "wheels")
        missing = invoke()
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn("no approved dependency lock", missing.stderr)
        git("add", "requirements/r2o-install-lock.json")
        git("-c", "user.name=R2O tests", "-c", "user.email=tests@example.invalid",
            "-c", "commit.gpgsign=false", "commit", "-m", "approved synthetic manifest")
        approved = invoke()
        self.assertEqual(approved.returncode, 0, approved.stderr)
        self.assertIn("ARTIFACT_CHECK_COMPLETE", approved.stdout)
        self.assertFalse((checkout / "r2o-venv").exists())
        self.assertFalse(list(checkout.glob(".r2o-install.*")))
        # A modified tracked manifest is rejected before staging.
        manifest.write_text("{}")
        dirty = invoke()
        self.assertNotEqual(dirty.returncode, 0)
        self.assertIn("tracked source is dirty", dirty.stderr)
        git("restore", "requirements/r2o-install-lock.json")
        # A dangling symlink at the intended venv path must not be followed.
        (checkout / "r2o-venv").symlink_to(self.root / "missing-target")
        occupied = invoke()
        self.assertNotEqual(occupied.returncode, 0)
        self.assertIn("venv already exists", occupied.stderr)
        self.assertFalse((self.root / "missing-target").exists())
        self.assertFalse(list(checkout.glob(".r2o-install.*")))

    def test_actual_installer_check_only_and_failure(self):
        if sys.implementation.name != "cpython" or sys.version_info[:2] < (3, 12):
            self.skipTest("artifact preflight requires CPython 3.12 or newer")
        checkout, _ = self.make_checkout()
        path, digest = self.write_lock()
        venv = self.root / "fresh venv"
        args = ["bash", str(checkout / "install-r2o.sh"), "--check-only",
                "--python", sys.executable, "--venv", str(venv),
                "--lock", str(path), "--lock-sha256", digest,
                "--wheelhouse", str(self.wheelhouse), "--skip-alu"]
        result = subprocess.run(args, env=self.installer_env(), capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ARTIFACT_CHECK_COMPLETE", result.stdout)
        self.assertFalse(venv.exists())
        row = self.policy["wheels"][0]
        (self.wheelhouse / row["file"]).write_bytes(b"tampered")
        result = subprocess.run(args, env=self.installer_env(), capture_output=True, text=True, timeout=30)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("SHA-256 mismatch", result.stderr)
        self.assertFalse(venv.exists())
        self.assertFalse(list(self.root.glob(".r2o-install.*")))


def dist(name, version, requires=(), extras=()):
    message = Message()
    message["Name"] = name
    for extra in extras:
        message["Provides-Extra"] = extra
    return SimpleNamespace(metadata=message, version=version, requires=requires)


class DependencyTests(unittest.TestCase):
    def setUp(self):
        self.policy = {"wheels": [{"name": "torch", "version": "2.13.0"},
                                  {"name": "triton", "version": "3.8.0"}]}
        self.torch = dist("torch", "2.13.0", ["triton==3.7.0"])
        self.triton = dist("triton", "3.8.0")
        self.packages = [self.torch, self.triton]

    def test_no_implicit_vendor_metadata_waiver(self):
        with self.assertRaisesRegex(ValueError, "torch: requires triton"):
            checker.check(self.policy, self.packages, [])

    def test_exact_approved_exception_only(self):
        self.policy["torch_triton_exception"] = {
            "requirement": "triton==3.7.0", "reason": "Reviewed test example",
        }
        checker.check(self.policy, self.packages, [])
        self.assertEqual(self.torch.requires, ["triton==3.7.0"])
        self.torch.requires.append("another-package>=1")
        with self.assertRaisesRegex(ValueError, "missing another-package"):
            checker.check(self.policy, self.packages, [])

    def test_stale_waiver_rejected(self):
        self.policy["torch_triton_exception"] = {
            "requirement": "triton==3.7.0", "reason": "Reviewed test example",
        }
        self.torch.requires = ["triton==3.8.0"]
        with self.assertRaisesRegex(ValueError, "unused"):
            checker.check(self.policy, self.packages, [])

    def test_changed_unapproved_or_missing_versions(self):
        self.torch.requires = []
        for packages, message in [
            ([self.torch], "locked package missing"),
            ([self.torch, dist("triton", "4.0")], "locked package missing or changed"),
            ([*self.packages, dist("unexpected", "1")], "unapproved installed"),
        ]:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                checker.check(self.policy, packages, [])

    def test_requires_python_must_admit_target_interpreter(self):
        self.torch.requires = []
        self.torch.metadata["Requires-Python"] = "<3"
        with self.assertRaisesRegex(ValueError, "Requires-Python"):
            checker.check(self.policy, self.packages, [])

    def test_installed_origins_reject_wrong_digest_filename_and_url_type(self):
        row = {"name": "torch", "version": "2.13.0", "file": "torch-2.13.0-py3-none-any.whl",
               "sha256": "a" * 64}
        good = {"url": "file:///private/" + row["file"],
                "archive_info": {"hashes": {"sha256": row["sha256"]},
                                 "hash": "sha256=" + row["sha256"]}}
        self.torch.read_text = lambda _: json.dumps(good)
        checker.check_origins([row], [self.torch])
        for mutation in ("digest", "filename", "remote", "missing"):
            with self.subTest(mutation=mutation):
                changed = json.loads(json.dumps(good))
                if mutation == "digest":
                    changed["archive_info"]["hashes"]["sha256"] = "b" * 64
                elif mutation == "filename":
                    changed["url"] = "file:///private/other.whl"
                elif mutation == "remote":
                    changed["url"] = "https://example.com/" + row["file"]
                self.torch.read_text = lambda _: None if mutation == "missing" else json.dumps(changed)
                with self.assertRaisesRegex(ValueError, "origin"):
                    checker.check_origins([row], [self.torch])

    def test_extras_closure_and_direct_url(self):
        self.torch.requires = ['device-lib==1; extra == "device-gfx1030"']
        self.torch.metadata["Provides-Extra"] = "device-gfx1030"
        checker.check(self.policy, self.packages, [])
        with self.assertRaisesRegex(ValueError, "missing device-lib"):
            checker.check(self.policy, self.packages, ["torch[device-gfx1030]"])
        self.torch.requires = ["triton @ https://example.com/triton.whl"]
        with self.assertRaisesRegex(ValueError, "direct URL dependency"):
            checker.check(self.policy, self.packages, [])


if __name__ == "__main__":
    unittest.main()


def test_security_json_migration_rejects_vulnerable_or_compat_distributions():
    import r2o_install_lock
    assert {"orjson", "meteorjson-orjson"} <= r2o_install_lock.FORBIDDEN
