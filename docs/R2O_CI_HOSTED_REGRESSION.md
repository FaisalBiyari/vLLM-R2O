# Hosted CPU qualification record — Correction 11

## Verified run

- Workflow: R2O CPU regression, ID 447126948
- Run: 48394936779, attempt 1, workflow_dispatch on main
- Source commit: 782b919170d24c49c227b17cf716f11296a50789
- Source tree: 33be824643a03b5766133dc38ed0c98ac50d9d47
- UTC: 2026-12-09 20:12:27 to 20:13:26 (59 seconds)
- Runner: Ubuntu 24.04, Python 3.12.3, pytest 7.4.4
- Result: all eight job steps successful; offline profile PASS.

| Suite | Passed |
| --- | ---: |
| ci-policy | 23 |
| installer | 24 |
| serving | 17 |
| launcher | 18 |
| environment | 48 |
| triton-policy | 30 |
| qr-agreement | 71 |
| Total | 231 |

Zero failures, errors or skips. No separately reported subtests under this
pytest version. These results apply to the source revision above, not
automatically to subsequent changes or native/installed-runtime profiles.

Artifact ID 16329179521:
`r2o-cpu-782b919170d24c49c227b17cf716f11296a50789-1`
(2856 bytes, expires 2027-01-08 20:13:22 UTC).
Archive SHA-256:
`de54d97eddd8df9b2cc96fd0242953af51a20b28eacdf47b12c85f1fb9e8d265`.
The downloaded archive hash, eight member names, summary.json revision,
tree, verdict and per-suite counts, and seven synthetic JUnit reports
were independently checked. The artifact contains count-only reports,
not raw test logs.

## Administrative acceptance

The owner supplied GitHub API output confirming Actions enabled, selected
actions only, GitHub-owned actions allowed, no extra patterns, verified
third-party creators disabled, full SHA pinning required, read-only default
token permissions and Actions PR approval disabled. Two earlier dispatches
while Actions was disabled remain inconsistent queued records with zero
jobs; they are not evidence of tests or a new CI failure.

The connector reports main as unprotected and cannot inspect the remaining
administrative contributor-approval settings. Before public release the
owner must verify external contributor approval and fork token/secret
restrictions, protect against force pushes/deletion, and require the CPU
gate for ordinary changes while retaining explicitly authorized maintainer
direct commits. Do not interpret this record as administrative acceptance.

Installed-runtime, physical hardware, native ABI and performance gates are
deferred to Correction 15. No production code was changed by this record.
