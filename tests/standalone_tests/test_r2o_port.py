# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real Git regression fixtures for full-tree porting, without network access."""

import hashlib
import importlib.util
import os
import subprocess
import tempfile
import unittest
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("r2o_port", ROOT / "tools/r2o_port.py")
port = importlib.util.module_from_spec(spec)
spec.loader.exec_module(port)


class PortTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="r2o-port-test-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        self.git("init", "-q", "--object-format=sha1")
        self.git("config", "core.filemode", "true")
        (self.repo / "remove").write_text("old")
        (self.repo / "text").write_text("before\n")
        self.base = self.commit("base")
        (self.repo / "remove").unlink()
        (self.repo / "text").write_text("after\n")
        (self.repo / "text").chmod(0o755)
        (self.repo / "binary").write_bytes(bytes(range(256)) * 3)
        (self.repo / "link").symlink_to("text")
        self.revision = self.commit("target")
        self.tree = self.git("rev-parse", "HEAD^{tree}")
        self.output = self.root / "export"

    def git(self, *args):
        return subprocess.check_output(
            ["git", "-C", str(self.repo), "-c", "user.name=R2O fixture",
             "-c", "user.email=r2o@example.invalid", "-c", "commit.gpgsign=false",
             "-c", "core.hooksPath=" + os.devnull, *args], text=True).strip()

    def commit(self, message):
        self.git("add", "-A")
        self.git("commit", "-qm", message)
        return self.git("rev-parse", "HEAD")

    def test_export_reproduces_binary_add_remove_symlink_and_mode(self):
        (self.repo / "text").write_text("uncommitted")
        status = self.git("status", "--porcelain")
        index = (self.repo / ".git/index").read_bytes()
        manifest = port.export_patch(self.repo, self.base, self.revision, self.output)
        patch = (self.output / "r2o.patch").read_bytes()
        self.assertEqual(manifest["tree"], self.tree)
        self.assertIn(b"GIT binary patch", patch)
        self.assertEqual(port.verify_patch(self.repo, self.base, self.tree, patch,
                                           manifest["patch_sha256"]), self.tree)
        self.assertEqual(self.git("status", "--porcelain"), status)
        self.assertEqual((self.repo / ".git/index").read_bytes(), index)
        with self.assertRaises(FileExistsError):
            port.export_patch(self.repo, self.base, self.revision, self.output)

    def test_export_verifies_without_target_objects_or_alternates(self):
        original = port.verify_patch
        calls = []

        def inspect(scratch, base, tree, patch, digest):
            calls.append(scratch)
            self.assertNotEqual(scratch.resolve(), self.repo.resolve())
            self.assertFalse((scratch / "objects/info/alternates").exists())
            self.assertEqual(port.commit_tree(scratch, base),
                             port.commit_tree(self.repo, base))
            target_blob = self.git("rev-parse", self.revision + ":binary")
            for oid in (self.revision, self.tree, target_blob):
                result = port.git(scratch, "cat-file", "--batch-check",
                                  data=(oid + "\n").encode()).decode().strip()
                self.assertEqual(result, oid + " missing")
            return original(scratch, base, tree, patch, digest)

        with mock.patch.object(port, "verify_patch", side_effect=inspect):
            manifest = port.export_patch(self.repo, self.base, self.revision,
                                         self.output)
        self.assertEqual(manifest["tree"], self.tree)
        self.assertEqual(len(calls), 1)
        self.assertFalse(calls[0].exists())

    def test_export_rejects_shallow_source(self):
        shallow = self.root / "shallow"
        subprocess.run(["git", "clone", "-q", "--depth=1", self.repo.as_uri(),
                        str(shallow)], check=True)
        with self.assertRaisesRegex(ValueError, "non-shallow"):
            port.export_patch(shallow, self.base, self.revision, self.output)
        self.assertFalse(self.output.exists())

    def test_wrong_hash_and_wrong_tree_fail(self):
        manifest = port.export_patch(self.repo, self.base, self.revision, self.output)
        patch = (self.output / "r2o.patch").read_bytes()
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            port.verify_patch(self.repo, self.base, self.tree, patch + b"\n",
                              manifest["patch_sha256"])
        with self.assertRaisesRegex(ValueError, "tree mismatch"):
            port.verify_patch(self.repo, self.base, "0" * 40, patch,
                              hashlib.sha256(patch).hexdigest())

    def test_invalid_or_nonancestor_revision_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "full lowercase"):
            port.export_patch(self.repo, "HEAD", self.revision, self.output)
        with self.assertRaises(subprocess.CalledProcessError):
            port.export_patch(self.repo, self.revision, self.base, self.output)
        self.assertFalse(self.output.exists())
