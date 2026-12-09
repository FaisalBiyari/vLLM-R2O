# Repository governance and public-release settings

The active CODEOWNERS, contribution and security policy identify the
independent fork maintainer. Original upstream policies are preserved in
upstream commit 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca; do not treat upstream maintainers as fork
reviewers or security contacts. The inherited upstream funding configuration
is retained as historical reference only; R2O does not solicit funding on
behalf of upstream.

Before publication, the repository owner must inspect actual collaborators,
outside collaborators and deploy keys; verify that only intended identities
have write/admin access; enable private vulnerability reporting; and review
external fork approval, read-only tokens and secret restrictions. Protect
main and release tags from unauthorized force pushes or deletion, require
the CPU check for ordinary changes and preserve an explicitly authorized
owner direct-commit path. CODEOWNERS is review routing, not access control.
The connector cannot make or independently verify these administrative
settings. Do not reduce protections to enable CI.


## Current configuration and unresolved owner checks

The source-level audit found upstream Mergify rules that routed reviewers
and updated PR branches, and an inherited self-hosted runner autoscaling
configuration. R2O now ships empty rule/runner maps; upstream originals
remain in Git history. No assumption is made that these apps are installed
or that the source change revokes an existing app's permissions.
Dependabot is limited to proposed GitHub Actions updates for manual review.
All eight issue forms route fork-specific reports to R2O and require
sanitized evidence, not unpinned diagnostic downloads or raw logs.
The CPU workflow is the sole active workflow definition. External
integrations must still be independently checked and disabled/restricted
where not needed (including Mergify, autoscaling, Buildkite, coverage,
webhooks and any deployment integrations).

At the start of Correction 13, main was reported as unprotected.
The rulesets read returned HTTP 403 citing plan limitations; collaborator
and deploy-key reads are not supported by the connector. The owner must
resolve those checks through their authorized GitHub session rather than
make the repository public merely to unlock protection features.
There were no open pull requests in the returned listing and seven
historical Dependabot branches in addition to main. Review their contents
and permissions before publication; do not delete branches or move tags
automatically.

### Owner-side evidence checklist

Use GitHub Settings and, where authorized, the GitHub CLI API. Keep raw
responses in a private audit directory. Verify pagination, errors and
permissions; an unavailable endpoint is NOT RUN, not an empty result.

- General: private until approved; owner-controlled direct commits; no
  unexpected collaborator/team/admin/write access, pending invitations,
  deploy keys with write permission, installed apps or OAuth access.
- Code security: private vulnerability reporting enabled before publication;
  owner-approved vulnerability reporting route; secret scanning and push
  protection where available; reviewed dependency alerts.
- Actions: read-only default token, no approval of PRs by Actions,
  GitHub-owned selected actions and full SHA pinning, external contributor
  approval and no fork access to secrets/write tokens. No unreviewed
  self-hosted runner, runner group, external CI app, environment or webhook.
- Protect main and release tags against unauthorized pushes, force pushes
  and deletion; require the verified CPU check for ordinary changes.
  Preserve an explicitly authorized owner direct-commit/bypass path;
  do not add an untrusted bypass or silently weaken security.
- Review repo visibility effects on old tags, branches, artifacts, releases,
  PRs/issues, attachments and other hosted content. Record the owner
  disposition; do not rewrite or delete anything without approval.

Read-only examples (run from an authenticated authorized account and
review actual responses privately; some endpoints require admin or a
supported plan):

```bash
REPO=FaisalBiyari/vLLM-R2O
gh api "repos/$REPO" --jq '{private,default_branch,allow_auto_merge}'
gh api --paginate "repos/$REPO/collaborators?affiliation=all" \
  --jq '.[] | {login,permissions}'
gh api --paginate "repos/$REPO/keys" --jq '.[] | {id,title,read_only}'
gh api --paginate "repos/$REPO/branches" --jq '.[] | {name,protected}'
gh api "repos/$REPO/branches/main/protection"
gh api "repos/$REPO/rulesets"
gh api "repos/$REPO/actions/permissions"
gh api "repos/$REPO/actions/permissions/selected-actions"
gh api "repos/$REPO/actions/permissions/workflow"
gh api "repos/$REPO/actions/permissions/fork-pr-workflows-private-repos"
gh api "repos/$REPO/private-vulnerability-reporting"
gh api --paginate "repos/$REPO/actions/runners" --jq '{total_count}'
```

If a setting is unavailable through the API, inspect the corresponding
owner Settings page and record its state or an explicit blocker. Do not
print token values or private runner identities in public evidence.
See [R2O_PUBLIC_RELEASE_AUDIT.md](R2O_PUBLIC_RELEASE_AUDIT.md) for the
maintainer return report and final publication criteria.
