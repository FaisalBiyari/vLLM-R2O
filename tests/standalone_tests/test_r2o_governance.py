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


def public_fixture():
    repo = "fixture/repo"
    account = {"login": "fixture", "id": 42}
    def rules(name, ident, kinds, bypass):
        return {"name": name, "id": ident, "target": "branch", "source_type": "Repository",
                "source": repo, "enforcement": "active",
                "conditions": {"ref_name": {"include": ["~ALL"], "exclude": []}},
                "bypass_actors": bypass,
                "rules": [{"type": k, **({"parameters": {"required_approving_review_count": 1,
                          "dismiss_stale_reviews_on_push": True}} if k == "pull_request" else {})}
                          for k in sorted(kinds)]}
    access = rules("Main", 1, mod.ACCESS_RULES,
                   [{"actor_id": 42, "actor_type": "User", "bypass_mode": "always"}])
    history = rules("R2O branch history integrity", 2, mod.HISTORY_RULES, [])
    return repo, account, access, history


def test_public_visibility_and_two_ruleset_policy():
    repo, account, access, history = public_fixture()
    def get(path, paginated=False):
        if path == "user":
            return account
        if path == "repos/" + repo:
            return {"private": False, "default_branch": "main", "full_name": repo, "allow_auto_merge": False}
        if path.endswith("/rulesets?includes_parents=true&per_page=100"):
            assert paginated
            return [access, history]
        if path.endswith("/rulesets/1"):
            return access
        if path.endswith("/rulesets/2"):
            return history
        if path.endswith("/actions/permissions/fork-pr-contributor-approval"):
            return {"approval_policy": "all_external_contributors"}
        return None
    report = mod.evaluate(repo, "a" * 40, "b" * 40, get)
    assert report["expected_visibility"] == "public"
    assert report["checks"]["repository_visibility_matches_policy"] == "PASS"
    assert report["checks"]["ruleset_owner_bypass_review"] == "PASS"
    assert report["checks"]["protection_no_force_push_or_delete"] == "PASS"
    assert report["checks"]["fork_workflows_restricted"] == "PASS"
    assert report["status"] == "BLOCKED" and report["authorization"] == "NOT_GRANTED"
    private = mod.evaluate(repo, "a" * 40, "b" * 40, get, expected_visibility="private")
    assert private["checks"]["repository_visibility_matches_policy"] == "FAIL"


def test_ruleset_missing_bypass_and_extra_actor_never_pass():
    repo, account, access, history = public_fixture()
    def get(path):
        return access if path.endswith("/1") else history
    assert mod.public_ruleset_pair(repo, account, [access, history], get) == "PASS"
    history.pop("bypass_actors")
    assert mod.public_ruleset_pair(repo, account, [access, history], get) == "NOT_RUN"
    history["bypass_actors"] = [{"actor_id": 42, "actor_type": "User", "bypass_mode": "always"}]
    assert mod.public_ruleset_pair(repo, account, [access, history], get) == "FAIL"
    history["bypass_actors"] = []
    access["bypass_actors"].append({"actor_id": 99, "actor_type": "Integration", "bypass_mode": "always"})
    assert mod.public_ruleset_pair(repo, account, [access, history], get) == "FAIL"


def test_ruleset_scope_and_rule_drift_never_pass():
    repo, account, access, history = public_fixture()
    def get(path):
        return access if path.endswith("/1") else history
    history["conditions"]["ref_name"]["exclude"] = ["refs/heads/main"]
    assert mod.public_ruleset_pair(repo, account, [access, history], get) == "FAIL"
    history["conditions"]["ref_name"]["exclude"] = []
    history["rules"].pop()
    assert mod.public_ruleset_pair(repo, account, [access, history], get) == "FAIL"
    assert mod.public_ruleset_pair(repo, account, [access], get) == "FAIL"
