# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import r2o_stage1_public_candidate as mod


def test_public_candidate_summary_exact_fields():
    data = {"status": mod.DISK, "required_free_bytes": 20 * mod.GIB, "observed_free_bytes": 19 * mod.GIB,
            "verified_wheel_count": 227, "manifest_sha256": "a" * 64, "private_path": "/private/test",
            "wheel_manifest": {"credentials": "do-not-export"}, "actual_metadata": {"private": "no"},
            "install_receipt": {"phase": "PIP_CHECK", "installed_count": 227, "origin_count": 227,
                                "pip_check": False, "diagnostic": ["RESOLUTION"], "raw": "do-not-export"}}
    assert mod.candidate_summary(data) == {
        "status": mod.DISK, "required_free_bytes": 20 * mod.GIB, "observed_free_bytes": 19 * mod.GIB,
        "verified_wheel_count": 227, "manifest_sha256": "a" * 64,
        "install_receipt": {"phase": "PIP_CHECK", "installed_count": 227, "origin_count": 227,
                            "pip_check": False, "diagnostic": ["RESOLUTION"]}}


@pytest.mark.parametrize("value", [None, [], {"status": ["secret"]}, {"status": "private/path"}])
def test_unrecognized_status_never_exported(value):
    assert mod.candidate_summary(value) == {"status": "UNCLASSIFIED"}


def test_invalid_counts_digests_and_diagnostics_not_exported():
    data = {"status": mod.CANDIDATE_PASS, "verified_wheel_count": True, "artifact_count": 228,
            "archive_bytes": 1025 * mod.GIB, "manifest_sha256": "secret", "requirements_sha256": "0" * 63,
            "install_receipt": {"phase": ["secret"], "installed_count": -1, "origin_count": 228,
                                "pip_check": 1, "guest_exit": -1, "diagnostic": ["HASH", "secret"]}}
    assert mod.candidate_summary(data) == {"status": mod.CANDIDATE_PASS, "install_receipt": {}}


def test_candidate_summary_is_not_approval():
    data = {"status": mod.CANDIDATE_PASS, "approval": "APPROVED", "full_install_pass": True,
            "native_abi_qualified": True, "gpu_qualified": True}
    assert mod.candidate_summary(data) == {"status": mod.CANDIDATE_PASS}
