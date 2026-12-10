# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("r2o_governance", ROOT / "tools/r2o_governance.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_denied_endpoints_are_not_empty_successes():
    report = mod.evaluate("fixture/repo", "a" * 40, "b" * 40, lambda *_: None)
    assert report["status"] == "BLOCKED"
    for key in ("owner_only_write_access", "no_pending_invitations", "no_write_deploy_keys",
                "main_protected", "private_vulnerability_reporting"):
        assert report["checks"][key] == "NOT_RUN"
    assert report["authorization"] == "NOT_GRANTED"


def test_owner_only_write_and_candidate_identity():
    def response(path, paginated):
        if "/collaborators?" in path:
            return [{"login": "fixture", "permissions": dict.fromkeys(
                ("admin", "maintain", "push", "triage", "pull"), True)},
                {"login": "fixture-unapproved-identity", "permissions": {"admin": False, "maintain": False,
                   "push": True, "triage": False, "pull": True}}]
        if path.endswith("/branches/main"):
            return {"protected": False, "commit": {"sha": "a" * 40,
                       "commit": {"tree": {"sha": "b" * 40}}}}
        if path.endswith("/actions/permissions/workflow"):
            return {"default_workflow_permissions": "write",
                    "can_approve_pull_request_reviews": True}
        return None
    report = mod.evaluate("fixture/repo", "a" * 40, "b" * 40, response)
    assert report["checks"]["candidate_main_identity"] == "PASS"
    for name in ("owner_only_write_access", "main_protected", "actions_token_readonly"):
        assert report["checks"][name] == "FAIL"
    assert report["status"] == "BLOCKED"
    assert "fixture-unapproved-identity" not in str(report)
