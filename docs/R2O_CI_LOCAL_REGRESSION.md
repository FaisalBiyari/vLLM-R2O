# Correction 11 — targeted local regression record

Date: 2026-12-09. This is a maintainer-session observation, **not a hosted
Actions artifact, a full offline profile pass, or a release qualification**.
See [CI policy and acceptance criteria](R2O_CI.md).

## Scope and provenance

- Tested source commit: `c10314b16273d5e48cdfb2db02f1826156b48b35`
- Source tree: `937bf082fb8c54a95c2e75bb6bc150d031517feb`
- Environment: Linux x86_64, unprivileged account, CPython 3.13.5,
  pytest 9.0.2, PyYAML 6.0.3 (not the hosted Ubuntu 24.04 / CPython 3.12 job).
- Method: materialized a partial snapshot of the eight files below and
  independently checked their Git blob hashes against the committed tree.
  No private host paths, credentials, raw logs or test parameters are retained.

| File | Verified Git blob SHA-1 |
| --- | --- |
| `.github/workflows/r2o-cpu.yml` | `e90def58e2b68cfdc5fdce5679be3ad6a4987108` |
| `tools/r2o_ci_policy.py` | `d243db07ea152c3c571bdcaf53b5aff86372a596` |
| `tools/r2o_ci_evidence.py` | `3f5f86c162004f8f070cce7e897deef312c49c26` |
| `tools/run_r2o_ci.py` | `08c32d9f0c18aa0d013c2565d2984bc20ae5930c` |
| `tools/r2o_ci_pytest_driver.py` | `67f24914a3dc35e2d00c9fef76d85f0e8cd5fa4c` |
| `tests/standalone_tests/test_r2o_ci_evidence.py` | `e43f84a42db3cfee87e7bf3a3a2fbc4531695419` |
| `tests/standalone_tests/test_r2o_ci_policy.py` | `ad36e4712bdd39b5f65d4db3762178e9612118ce` |
| `tests/standalone_tests/test_r2o_ci_runner.py` | `439baa33bf60e6f82db01bb6fe8b8f7e7891b570` |

The three committed CI test files were executed using an isolated Python
interpreter, disabled pytest plugin autoload and no conftest or cache provider.
Selection excluded only the checkout-dependent
`test_committed_inventory_is_complete` test, since a full private checkout
was unavailable.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -I -B -m pytest \
  --noconftest -q -p no:cacheprovider \
  -k 'not test_committed_inventory_is_complete' \
  tests/standalone_tests/test_r2o_ci_policy.py \
  tests/standalone_tests/test_r2o_ci_runner.py \
  tests/standalone_tests/test_r2o_ci_evidence.py
```

Observed result: **22 primary tests passed, 47 subtests passed, 1
deselected, 0 failures** (11.14 seconds). This covers the CI infrastructure,
including the real pytest and Git subprocess tests, independent subtest
audit, workflow validation and evidence export. The committed regression
inventory was separately checked via the full GitHub tree: 25 declared
regression files present, no named R2O regression files unclassified.

## Open acceptance gates

The local execution environment could not resolve GitHub for a full
checkout, and the repository connector did not expose workflow dispatch
or administrative Actions settings. At the time of this historical local observation, no actual hosted R2O CPU
run or artifact had been observed. See R2O_CI_HOSTED_REGRESSION.md for the
subsequently verified hosted run; later revisions require their own evidence. Main was reported unprotected; detailed
branch protection and ruleset reads were denied.

Do not interpret these results as passes for the remaining six offline
suites. Execute the full seven-suite offline profile on the reviewed
revision through the hosted workflow, verify the matching completed run
and retain its sanitized artifact. Independently confirm the repository
Actions and branch settings with an authorized administrator. Native and
GPU qualification remain deferred to Correction 15.
