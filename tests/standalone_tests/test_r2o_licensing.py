# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify the reviewed vendored source inventory and distribution notices."""

import hashlib
import json
import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / "vllm/third_party/triton_kernels"


def blob_sha(path):
    data = path.read_bytes()
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def test_triton_sources_and_license_match_reviewed_inventory():
    manifest = json.loads((ROOT / "docs/R2O_TRITON_VENDOR.json").read_text())
    assert manifest["schema"] == 1
    assert manifest["revision"] == "669b31acc1dd1b3fd93286afd5db67f65d9f7557"
    assert manifest["license_blob"] == "1d0238e86b1b43e123c9eb136eb0b2c0e1658d63"
    assert blob_sha(VENDOR / "LICENSE") == manifest["license_blob"]
    assert manifest["repository"] == "https://github.com/ROCm/triton"
    assert manifest["source_directory"] == "python/triton_kernels/triton_kernels"
    expected = {row["path"]: row for row in manifest["files"]}
    assert len(manifest["files"]) == len(expected) == 47
    tracked = subprocess.check_output(
        ["git", "-C", str(ROOT), "ls-files", "-z", "--", str(VENDOR)]
    ).decode().split("\0")
    actual = {Path(p).relative_to(VENDOR.relative_to(ROOT)).as_posix()
              for p in tracked if p}
    assert actual == set(expected) | {"LICENSE"}
    for path, row in expected.items():
        item = VENDOR / path
        assert item.is_file() and not item.is_symlink()
        assert blob_sha(item) == row["git_blob"], path
        assert row["mode"] in ("100644", "100755")
        assert bool(item.stat().st_mode & 0o111) == (row["mode"] == "100755")


def test_source_distribution_declares_required_notices():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    required = {"LICENSE", "NOTICE", "vllm/third_party/triton_kernels/LICENSE",
                "vllm/third_party/flash_linear_attention/LICENSE"}
    assert required <= set(project["license-files"])
    manifest = (ROOT / "MANIFEST.in").read_text().splitlines()
    for path in required:
        assert (ROOT / path).is_file()
        assert "include " + path in manifest
    assert project["name"] == "vllm"
    assert project["urls"]["Homepage"] == "https://github.com/FaisalBiyari/vLLM-R2O"


def test_upstream_licenses_and_modified_fla_notices_are_preserved():
    assert blob_sha(ROOT / "LICENSE") == "261eeb9e9f8b2b4b0d119366dda99c6fd7d35c64"
    fla = ROOT / "vllm/third_party/flash_linear_attention"
    assert blob_sha(fla / "LICENSE") == "559c4d95cdff5c448233984c1a43417b77cd97d6"
    for name in ("chunk_delta_h.py", "chunk_o.py", "chunk_scaled_dot_kkt.py",
                 "cumsum.py", "solve_tril.py", "wy_fast.py"):
        contents = (fla / "ops" / name).read_text()
        assert "SPDX-License-Identifier: Apache-2.0" in contents, name
        assert "SPDX-FileCopyrightText: Songlin Yang, Yu Zhang" in contents, name
        assert "Copyright (c) 2023-2025, Songlin Yang, Yu Zhang" in contents, name


def test_external_rdna_reference_is_disclosed_in_source_and_notice():
    revision = "c6d99ca30580f0ce6a97a168fa53bf9c6ee6b2af"
    notice = (ROOT / "NOTICE").read_text()
    assert "https://github.com/opengfx1030/vllm-rdna" in notice
    assert revision in notice
    for path in ("csrc/rocm/layernorm_gemma.cu",
                 "vllm/model_executor/kernels/linear/mixed_precision/rdna2_w4a16.py"):
        text = (ROOT / path).read_text()
        assert "SPDX-License-Identifier: Apache-2.0" in text
        assert "opengfx1030/vllm-rdna" in text
        assert revision in text


def test_no_inherited_mergify_or_autoscaling_rules():
    import yaml

    github = ROOT / ".github"
    assert yaml.safe_load((github / "mergify.yml").read_text()) == {
        "pull_request_rules": []}
    assert yaml.safe_load((github / "scale-config.yml").read_text()) == {
        "runner_types": {}}
    dependabot = yaml.safe_load((github / "dependabot.yml").read_text())
    assert len(dependabot["updates"]) == 1
    assert dependabot["updates"][0]["package-ecosystem"] == "github-actions"
    assert (github / "CODEOWNERS").read_text().splitlines()[-1] == "* @FaisalBiyari"


def test_public_issue_forms_require_privacy_review_without_raw_dumps():
    import yaml

    directory = ROOT / ".github/ISSUE_TEMPLATE"
    forms = sorted(directory.glob("[0-9]*.yml"))
    assert len(forms) == 8
    for form in forms:
        raw = form.read_text()
        data = yaml.safe_load(raw)
        body = data["body"]
        assert "https://github.com/FaisalBiyari/vLLM-R2O/issues" in raw
        assert "https://github.com/FaisalBiyari/vLLM-R2O/security/policy" in raw
        assert "sanitized information only" in raw
        assert "raw.githubusercontent.com" not in raw
        assert "wget " not in raw and "curl " not in raw
        assert "collect_env.py" not in raw
        assert "github.com/vllm-project/vllm/issues" not in raw
        fields = {entry["id"]: entry for entry in body if "id" in entry}
        assert fields["revision"]["validations"]["required"] is True
        assert fields["details"]["validations"]["required"] is True
        assert fields["privacy"]["attributes"]["options"][0]["required"] is True


def test_private_evidence_and_keys_are_ignored_but_release_lock_is_trackable():
    for name in (".r2o-private/report.json", "r2o-qualification-private/log.txt",
                 "r2o-venv/bin/python", ".env", ".env.local", "candidate.whl",
                 "private.pem", "private.key", "model.safetensors"):
        result = subprocess.run(
            ["git", "-C", str(ROOT), "check-ignore", "--no-index", "-q", name],
            check=False)
        assert result.returncode == 0, name
    result = subprocess.run(
        ["git", "-C", str(ROOT), "check-ignore", "--no-index", "-q",
         "requirements/r2o-install-lock.json"], check=False)
    assert result.returncode == 1
