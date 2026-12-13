# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read-only owner-side GitHub governance evidence, never changes settings."""

import argparse
import datetime
import json
import os
import re
import subprocess
from pathlib import Path

CHECKS = ("repository_visibility_matches_policy", "owner_authenticated", "candidate_main_identity",
          "owner_only_write_access", "no_pending_invitations", "no_write_deploy_keys",
          "no_external_webhooks", "no_self_hosted_runners", "actions_token_readonly",
          "fork_workflows_restricted", "private_vulnerability_reporting",
          "main_protected", "protection_no_force_push_or_delete",
          "actions_allowlist_review", "ruleset_owner_bypass_review",
          "tag_protection_review", "external_app_review", "hosted_content_review")


def read_api(endpoint, paginated=False):
    # No write method, token retrieval, redirects to other hosts, raw API output,
    # or use of user-supplied endpoints. gh uses the existing owner login.
    command = ["gh", "api", "--hostname", "github.com", "--method", "GET"]
    if paginated:
        command += ["--paginate", "--slurp"]
    command += [endpoint]
    proc = subprocess.run(command, capture_output=True, timeout=90, check=False)
    if proc.returncode != 0 or len(proc.stdout) > 16 * 1024 * 1024:
        return None
    try:
        data = json.loads(proc.stdout)
        if paginated:
            if not isinstance(data, list) or not all(isinstance(p, list) for p in data):
                return None
            return [item for page in data for item in page]
        return data
    except (ValueError, TypeError):
        return None


HISTORY_RULES = {"deletion", "non_fast_forward", "required_linear_history"}
ACCESS_RULES = HISTORY_RULES | {"creation", "update", "required_signatures", "pull_request"}
RULESET_NAMES = {"Main", "R2O branch history integrity"}


def public_ruleset_pair(repo, account, listed, get):
    """Verify the observed owner exception and separate no-bypass history gate.

    Missing bypass_actors is an unavailable read, never an empty bypass list.
    Tag protections and installed applications still need owner review.
    """
    if account is None or listed is None:
        return "NOT_RUN"
    try:
        if (account["login"].casefold() != repo.split("/")[0].casefold()
                or type(account["id"]) is not int or account["id"] <= 0):
            return "FAIL"
        if not isinstance(listed, list):
            return "NOT_RUN"
        active = [r for r in listed if r["target"] == "branch" and r["enforcement"] == "active"]
        if len(active) != 2 or {r["name"] for r in active} != RULESET_NAMES:
            return "FAIL"
        for row in active:
            ident = row["id"]
            if type(ident) is not int or ident <= 0:
                return "NOT_RUN"
            detail = get("repos/" + repo + "/rulesets/" + str(ident))
            if detail is None or "bypass_actors" not in detail:
                return "NOT_RUN"
            if (detail["id"] != ident or detail["name"] != row["name"]
                    or detail["source_type"] != "Repository"
                    or detail["source"].casefold() != repo.casefold()
                    or detail["target"] != "branch" or detail["enforcement"] != "active"
                    or detail["conditions"] != {"ref_name": {"include": ["~ALL"], "exclude": []}}):
                return "FAIL"
            rules = detail["rules"]
            types = {r["type"] for r in rules}
            history = row["name"] == "R2O branch history integrity"
            expected = HISTORY_RULES if history else ACCESS_RULES
            bypass = [] if history else [{"actor_id": account["id"], "actor_type": "User", "bypass_mode": "always"}]
            if types != expected or len(rules) != len(expected) or detail["bypass_actors"] != bypass:
                return "FAIL"
            if not history:
                pr = next(r["parameters"] for r in rules if r["type"] == "pull_request")
                if (type(pr["required_approving_review_count"]) is not int
                        or pr["required_approving_review_count"] < 1
                        or pr["dismiss_stale_reviews_on_push"] is not True):
                    return "FAIL"
        return "PASS"
    except (KeyError, TypeError, AttributeError, ValueError, OSError, subprocess.SubprocessError):
        return "NOT_RUN"


def evaluate(repo, revision, tree, get=read_api, expected_visibility="public"):
    if expected_visibility not in ("public", "private"):
        raise ValueError("invalid expected visibility policy")
    if not re.fullmatch(r"[A-Za-z0-9-]+/[A-Za-z0-9_.-]+", repo):
        raise ValueError("invalid repository identity")
    if not all(re.fullmatch(r"[0-9a-f]{40}", value) for value in (revision, tree)):
        raise ValueError("invalid candidate identity")
    owner = repo.split("/")[0].casefold()
    checks = dict.fromkeys(CHECKS, "NOT_RUN")
    counts = {}
    def call(endpoint, paginated=False):
        try:
            return get(endpoint, paginated)
        except (OSError, subprocess.SubprocessError):
            return None

    def check(name, observed, predicate):
        if observed is None:
            return
        try:
            checks[name] = "PASS" if predicate(observed) else "FAIL"
        except (KeyError, TypeError, AttributeError, ValueError):
            checks[name] = "NOT_RUN"

    prefix = "repos/" + repo
    account = call("user")
    check("owner_authenticated", account,
          lambda d: d["login"].casefold() == owner)
    data = call(prefix)
    check("repository_visibility_matches_policy", data,
          lambda d: d["private"] is (expected_visibility == "private") and d["default_branch"] == "main"
          and d["full_name"].casefold() == repo.casefold()
          and d["allow_auto_merge"] is False)
    branch = call(prefix + "/branches/main")
    check("candidate_main_identity", branch,
          lambda d: d["commit"]["sha"] == revision
          and d["commit"]["commit"]["tree"]["sha"] == tree)
    check("main_protected", branch, lambda d: d["protected"] is True)

    collaborators = call(prefix + "/collaborators?affiliation=all&per_page=100", True)
    def collaborators_ok(rows):
        counts["collaborators"] = len(rows)
        if not isinstance(rows, list):
            raise ValueError("invalid response")
        for row in rows:
            permissions = row["permissions"]
            required = ("admin", "maintain", "push", "triage", "pull")
            if not all(type(permissions[k]) is bool for k in required):
                raise ValueError("invalid permission fields")
            if row["login"].casefold() != owner and any(permissions[k]
                    for k in ("admin", "maintain", "push", "triage")):
                return False
        return True
    check("owner_only_write_access", collaborators, collaborators_ok)
    invitations = call(prefix + "/invitations?per_page=100", True)
    check("no_pending_invitations", invitations, lambda rows: isinstance(rows, list) and not rows)
    keys = call(prefix + "/keys?per_page=100", True)
    check("no_write_deploy_keys", keys,
          lambda rows: isinstance(rows, list) and all(r["read_only"] is True for r in rows))
    hooks = call(prefix + "/hooks?per_page=100", True)
    check("no_external_webhooks", hooks, lambda rows: isinstance(rows, list) and not rows)
    runners = call(prefix + "/actions/runners?per_page=100")
    check("no_self_hosted_runners", runners,
          lambda d: type(d["total_count"]) is int and d["total_count"] == 0 and d["runners"] == [])
    workflow = call(prefix + "/actions/permissions/workflow")
    check("actions_token_readonly", workflow,
          lambda d: d["default_workflow_permissions"] == "read"
          and d["can_approve_pull_request_reviews"] is False)
    if expected_visibility == "public":
        forks = call(prefix + "/actions/permissions/fork-pr-contributor-approval")
        check("fork_workflows_restricted", forks,
              lambda d: d["approval_policy"] == "all_external_contributors")
    else:
        forks = call(prefix + "/actions/permissions/fork-pr-workflows-private-repos")
        check("fork_workflows_restricted", forks,
              lambda d: d["run_workflows_from_fork_pull_requests"] is False
              or (d["send_write_tokens_to_workflows"] is False
                  and d["send_secrets_and_variables"] is False
                  and d["require_approval_for_fork_pr_workflows"] is True))
    reporting = call(prefix + "/private-vulnerability-reporting")
    check("private_vulnerability_reporting", reporting, lambda d: d["enabled"] is True)
    if expected_visibility == "public":
        listed = call(prefix + "/rulesets?includes_parents=true&per_page=100", True)
        pair = public_ruleset_pair(repo, account, listed, call)
        checks["ruleset_owner_bypass_review"] = pair
        checks["protection_no_force_push_or_delete"] = pair
    else:
        protection = call(prefix + "/branches/main/protection")
        check("protection_no_force_push_or_delete", protection,
              lambda d: d["allow_force_pushes"]["enabled"] is False
              and d["allow_deletions"]["enabled"] is False)
        if call(prefix + "/rulesets") is not None:
            checks["ruleset_owner_bypass_review"] = "REVIEW_REQUIRED"
    # Installed apps, external integrations, and effective tag protection
    # still require independent owner review. No unavailable read is a pass.
    if call(prefix + "/actions/permissions") is not None:
        checks["actions_allowlist_review"] = "REVIEW_REQUIRED"
    checks["tag_protection_review"] = "REVIEW_REQUIRED"
    checks["external_app_review"] = "REVIEW_REQUIRED"
    checks["hosted_content_review"] = "REVIEW_REQUIRED"
    status = "BLOCKED" if any(value in ("FAIL", "NOT_RUN") for value in checks.values()) else "OWNER_REVIEW_REQUIRED"
    return {"schema": 2, "revision": revision, "tree": tree,
            "repository": repo, "expected_visibility": expected_visibility, "checks": checks, "counts": counts,
            "status": status, "authorization": "NOT_GRANTED",
            "observed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--tree", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--visibility", choices=("public", "private"), default="public")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        report = evaluate(args.repo, args.revision, args.tree, expected_visibility=args.visibility)
        with args.output.open("x") as stream:
            json.dump(report, stream, sort_keys=True, indent=2)
            stream.write("\n")
        print(report["status"] + ": no settings changed; independent owner review required.")
    except (ValueError, OSError):
        parser.exit(1, "Governance evidence collection failed.\n")


if __name__ == "__main__":
    main()
