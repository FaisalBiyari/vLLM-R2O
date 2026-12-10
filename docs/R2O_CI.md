# R2O automated regression and qualification policy — Correction 11

The fork's CI is distinct from the inherited upstream vLLM infrastructure.
A passing CPU check is not native ROCm, ABI, numerical, or serving
qualification. Run every applicable profile on the same reviewed source
revision and independently approved build inputs before claiming support.

## Active hosted CI and trust boundary

[.github/workflows/r2o-cpu.yml](../.github/workflows/r2o-cpu.yml) runs on
pushes and pull requests targeting main and on explicit manual dispatch
from main. It uses an ephemeral Ubuntu 24.04 GitHub-hosted runner, CPython
3.12, full-SHA-pinned checkout and artifact-upload actions, no persisted
checkout credential, and read-only repository permissions. Only trusted main runs fetch full Git history for the exact upstream-to-R2O tree reproduction gate; external PR runs retain shallow checkout. The exporter reconstructs the target in a fresh local bare object store containing only the pinned base snapshot, without target commit/tree objects or alternate object stores. The generated patch is private runner-local data, never uploaded. This is not a separately acquired upstream clone; complete the independent release-candidate handoff in [R2O_PORTING.md](R2O_PORTING.md). No repository secrets, privileged PR/comment
events, self-hosted runner, deployment or publishing jobs are used.
CPU tools are installed from the runner's signed Ubuntu repositories before
contributed code is checked out; versions are printed. Distro security
updates may change these versions. This is not a fully content-addressed OS
image or the approved ROCm dependency lock.

The 16 upstream GitHub Actions definitions were moved byte-for-byte to
.github/upstream-workflows/ (inactive), including upstream-only bot,
label, comment/Buildkite, recipe, Rust publication, pre-commit, and other
jobs. The earlier narrow R2O installer and serving workflows are preserved
under .github/retired-r2o-workflows/ and covered by the consolidated gate.
The inherited .buildkite tree and workflow helper scripts are retained for
upstream portability, not enrolled as R2O release automation. Do not give
them upstream tokens or register shared hardware runners. Dependabot may
propose action pin updates, which require review; the ROCm wheel manifest
remains under separate approved-release control.

The static policy parses active workflow YAML with duplicate-key rejection
and compares its complete semantic structure with an independently maintained
reviewed contract: exact triggers, hosted job, conditions, step order and
commands, read-only permissions, exact checkout/upload action commits,
no persisted credentials, and the sanitized-only artifact path. A semantic
workflow or action-pin change must update the contract and its regression
tests after review; Dependabot proposals alone are not an approval. This is
defense in depth, not an authorization boundary against a contributor
changing both the workflow and validator. The fork maintainer owns CI,
qualification tooling/tests, the dependency lock and CI policy in CODEOWNERS.

Before public release, an authorized repository owner must separately verify
Settings > Actions > General: Actions enabled for the approved pinned
actions; read-only default tokens; no write tokens or secrets for external
fork workflows; external contributor approval; and no Actions-created or
approved PRs. Protect main against force pushes/deletion and require the
reviewed CPU check for ordinary changes, with only the intentionally
authorized maintainer bypass where direct correction commits are necessary.
CODEOWNERS alone does not enforce these settings. Do not enable broad write
permissions, privileged fork events, or persistent lab runners to make the
workflow execute. Private-repository plan restrictions may prevent protection;
resolve that with the repository owner before public release.

### Preliminary hosted source audit (Phase 18)

[.github/workflows/r2o-source-audit.yml](../.github/workflows/r2o-source-audit.yml)
runs only on main, on explicit manual dispatch or changes to the audit
workflow/script. It uses a full-depth checkout and an independently
pinned Gitleaks 8.30.1 archive SHA-256 checked before checkout. It does not
install candidate dependencies, execute candidate packages, persist
checkout credentials, use repository secrets or publish anything.

The audit checks Git object integrity, scans the history reachable from
local checkout refs and materializes the exact candidate Git blobs into
a private directory for a second scan. Symlink objects are treated as
inert text; unsupported tree entries block the run. Its artifact contains
counts and digests only, including the source-inventory digest and
observed SPDX-header count. The report also classifies findings by exact
upstream-base blob identity (current tree) or commit reachability (history).
Changed/new paths and commits outside the base history require private review;
these categories do not establish who introduced a finding, whether it is
real or whether it is safe. Raw matches, filenames, refs, scanner logs
and file inventory are not uploaded. While GitHub reports the repository
as private, the report additionally includes restricted review locators
(commit/blob IDs, scanner rule and numeric line ranges) for fork-difference
findings only. Never publish that private locator artifact. For public
repositories or a missing privacy flag, only counts/digests are emitted. A successful workflow can report
TRIAGE_REQUIRED; NO_MATCHES_OBSERVED is not proof of no secrets.
The report explicitly sets release_qualification to NOT_ESTABLISHED.

The scanner distribution digest was obtained from its upstream GitHub
release asset metadata. This is a pinned acquisition, not independent
publisher signature verification. The hosted scope is narrower than a
maintainer's fresh mirror and complete privacy/license/SBOM review.
Follow [the release audit](R2O_PUBLIC_RELEASE_AUDIT.md) for the mandatory
final gate.

### Publisher inventory and bounded read-only probe (Phase 19)

The main-only [dependency inventory workflow](../.github/workflows/r2o-dependency-inventory.yml)
observes the exact requested pins for the approved-profile candidate on
separate official publisher indexes, not a package-index resolver. Its
optional bounded artifact inspection computes observed hashes, validates
wheel RECORD and metadata, and inspects the selector sdist without
building it. No downloaded artifact is installed, executed, uploaded,
or approved. See [release build handoff](R2O_RELEASE_BUILD_HANDOFF.md)
for the scope and remaining independent supplier, dependency closure
and build gates.

## Run the dependency-light CPU gate

Use a clean checkout on the exact reviewed commit, an unprivileged Linux
account, Python 3.12+ and approved local pytest, PyYAML, packaging, pip,
venv/ensurepip, C++ compiler, CMake, OpenSSL and Git. No GPU, model
downloads, ROCm wheel installation, or actual native build is needed.

```bash
REV=$(git rev-parse HEAD)
python3 -I -B tools/run_r2o_ci.py --check
python3 -I -B tools/run_r2o_ci.py --plan
python3 -I -B tools/run_r2o_ci.py --profile offline \
  --revision "$REV" --report "/tmp/r2o-cpu-${REV:0:12}"
```

The report path must be new, outside the checkout, with an existing trusted
parent. Run without sudo. The offline profile uses the actual committed
Python registry and policy modules, mocked external services, real host C++
and CMake Boolean parsers, real Python subprocesses, synthetic wheels, TLS
fixtures, and Linux pidfd/subreaper lifecycle tests. The offline registry
test loads the production source without initializing Torch. No fake
implementation replaces the policy under test.

## Hosted run and retained evidence

Use the repository's Actions > R2O CPU regression > Run workflow menu on
main if a normal commit did not create a run. An authenticated maintainer
can also dispatch it with GitHub CLI:

```bash
gh workflow run r2o-cpu.yml --repo FaisalBiyari/vLLM-R2O --ref main
gh run list --repo FaisalBiyari/vLLM-R2O --workflow r2o-cpu.yml --branch main --limit 5
```

A workflow marked active or a successful Dependabot job is not evidence of
a CPU regression run. Confirm the run's head SHA matches the reviewed commit,
the offline job and its regression/full-tree reproduction/export/upload steps actually executed
and succeeded, and its artifact is present. Archive the run ID, attempt,
head SHA, tree SHA, artifact digest and sanitized summary for the candidate.
Review failures from the actual job logs; do not mark a missing or skipped
run as passed.

On successful main push/manual runs only, the exporter rechecks every raw
JUnit report, independent pytest subtest audit, suite selection and source/tree
hash against the complete passing CPU summary. It creates a new private
directory containing only an allowlisted summary.json and regenerated JUnit
files with synthetic numbered case IDs. No raw test names/parameters, host
paths, captured output, tracebacks or arbitrary environment metadata are
copied. The pinned upload action retains this directory for 30 days under
r2o-cpu-<head-sha>-<run-attempt>. Missing evidence or upload failure fails the
main gate. PR runs execute the same regressions but do not publish trusted
main evidence; failed runs do not upload a passing artifact. Normal GitHub
job logs are separate from this sanitized artifact. Retain release evidence
outside GitHub before expiration.

For a complete passing local offline run, the same allowlisted export can be
produced using fresh paths:

```bash
REV=$(git rev-parse HEAD)
python3 -I -B tools/r2o_ci_evidence.py \
  --input "/tmp/r2o-cpu-${REV:0:12}" \
  --output "/tmp/r2o-evidence-${REV:0:12}" \
  --revision "$REV" --tree "$(git rev-parse HEAD^{tree})"
```

## Profile coverage

| Profile | Required coverage | Environment |
| --- | --- | --- |
| offline | CI gate, installer, serving, launcher, env policy, Triton policy, QR agreement | CPU-only |
| runtime-policy | Architecture mock tests, ALU selection/ABI policy, actual CLI/ASGI auth integration, managed graph policy, QR startup/Gloo, RCCL dispatch, AITER fallback | Matching installed ROCm wheel and test tools; no native kernel qualification |
| gfx1030-core | Raw native validation, independent FP64/FP32 numerical references, graph ownership and replay, GEMM/RMSNorm, SplitKV/WideUA, Triton GDN | At least two visible gfx1030 devices |
| gfx1030-alu | Companion attention routes, invalid inputs, shared KV, graph metadata and GDN prefill/decode numerical references | Qualified gfx1030 ALU companion and ROCm wheel |
| gfx1030-triton | Actual selected GDN kernels, pinned AMD Triton, dense/packed numerics and graph replay | Qualified gfx1030 Triton build |
| gfx1030-qr | External native QR vs RCCL and FP64, invalid native tensors, missing-module LLM fallback | Separately qualified TP2 and TP4 XGMI/peer-atomic groups, approved external module |
| architecture-model | Real TP1/TP2 worker device/backend detection, stock-vs-auto generation and real RCCL fallback sum on each TP2 rank | Matching ROCm build; separate gfx1030 and gfx90a runs, and other claimed architectures |
| cdna-qr | Built-in QR codec/policy, two-GPU numerical and RCCL graph replay, MP/Ray generation | Qualified gfx942 or gfx950 TP2; no gfx90a QR activation |
| experimental-legacy-ar | Standalone legacy raw custom-AR numerical experiment | Separately qualified lab group only; **not** a supported serving route or release requirement |

The manifest is explicit and inventory validation rejects newly added
test_r2o_*.py files that are not classified. It includes the earlier
test_force_first_config.py, AITER fallback and built-in ROCm QR tests.
The broader upstream test suite is not covered by this targeted inventory;
run appropriate upstream non-regression suites separately for each claimed
architecture and port. Additional CDNA group sizes require their own
qualification; the current real built-in QR matrix exercises TP2.

## Run installed-runtime and GPU tests

Only an operator should run these profiles on an isolated, dedicated lab
machine/VM with exclusively reserved GPUs and trusted source. Do not attach
a persistent personal or production GPU machine to public pull-request CI.
Use a fresh checkout, independently reviewed test dependencies, and the
matching approved installed vLLM/ROCm wheel, not an editable installation.
Activate the qualified ROCm environment/library paths first. The runner
checks the full Git SHA, clean checkout, recorded install revision and
selected installed Python source hashes. For a reviewed equivalent manual
build, an explicit --runtime-record may point to its independently verified
record directory containing source-commit.txt, source-tree.txt, the
approved dependency-lock.json and dependency-lock.sha256, wheels/ with
the exact retained wheel and a reviewed ABI record, plus INSTALL_COMPLETE
bound to those actual hashes. RDNA uses the installer's wheel-audit.json
and native-abi.json. CDNA requires qualification-runtime.json as defined
in [R2O_FINAL_QUALIFICATION.md](R2O_FINAL_QUALIFICATION.md).
The runner compares every installed vllm package member to its retained
wheel and rejects unexpected Python/native files, checks the selected
native ABI and companion identity, and records wheel/lock/ABI/native
hashes. This does not prove that every native object was built from the
source or that the manually reviewed evidence is authentic. Do not create
records merely to bypass checks.

The runner archives committed tests and pyproject.toml into a temporary
directory without the source vllm package; imports should resolve to the
installed wheel, including spawned workers. Every suite runs in its own
pytest interpreter with plugin auto-loading disabled. It clears inherited
R2O/ALU/NCCL tuning and selected credential variables, uses local internal
addresses and an isolated RPC directory, and sets Hugging Face/Transformers
offline and telemetry opt-outs. This is not an OS-level network sandbox or
a complete credential scrub; use a disposable account/VM and enforce egress
restrictions externally. Preserve the intended GPU visibility masks and
approved library paths. A baseline GPU run refuses HSA architecture spoof
variables; explicitly overridden deployments require independent qualification
and documentation, not relaxed gates. The normal serving override remains
supported. Verify physical GPU identity independently (including AMD SMI,
PCI identity, peer access and peer atomics); runtime-reported architecture
alone is not sufficient.

Examples after the approved runtime is installed:

```bash
REV=$(git rev-parse HEAD)
PY=/absolute/path/to/qualified-venv/bin/python
# Use a separate new report directory for each run.
"$PY" -I -B tools/run_r2o_ci.py --profile runtime-policy \
  --revision "$REV" --report /tmp/r2o-runtime-policy

for profile in gfx1030-core gfx1030-alu gfx1030-triton; do
  ROCR_VISIBLE_DEVICES=0,1 "$PY" -I -B tools/run_r2o_ci.py \
    --profile "$profile" --arch gfx1030 --devices 2 \
    --revision "$REV" --report "/tmp/r2o-$profile" || exit 1
done
```

For model and collective profiles, obtain a reviewed local snapshot of
Qwen/Qwen2.5-0.5B-Instruct, pinned to an independently reviewed revision
with verified config, tokenizer and safetensors hashes. Keep the snapshot
read-only. The runner requires config and safetensors and records the
config hash; independently retain the full model manifest. No model
download is performed by the runner. Direct historical pytest commands
may still use their original model ID, unlike the qualification entrypoint.

```bash
# Only after independent physical peer/atomic and XGMI qualification:
MODEL_DIR=/trusted/models/Qwen2.5-0.5B-Instruct-reviewed
QR_MODULE=/trusted/native/qualified-r2o-qr.so
QR_SHA256='REPLACE_WITH_APPROVED_64_HEX_DIGIT_SHA256'

ROCR_VISIBLE_DEVICES=0,1 "$PY" -I -B tools/run_r2o_ci.py \
  --profile gfx1030-qr --arch gfx1030 --devices 2 --tp 2 --peer-qualified \
  --model-dir "$MODEL_DIR" --qr-module "$QR_MODULE" --qr-sha256 "$QR_SHA256" \
  --revision "$REV" --report /tmp/r2o-qr-tp2

# Repeat with 4 qualified visible devices, --devices 4 --tp 4 and a new
# report directory. The missing-module model subtest itself uses TP2.
ROCR_VISIBLE_DEVICES=0 "$PY" -I -B tools/run_r2o_ci.py \
  --profile architecture-model --arch gfx1030 --devices 1 \
  --model-dir "$MODEL_DIR" --revision "$REV" --report /tmp/r2o-model-gfx1030
```

For the reviewed small fixture, use exactly one visible device with --tp 1
(default) or exactly two with --tp 2. The TP2 test uses a real FP16
communicator sum and checks RCCL fallback on every worker, then compares
model outputs. It does not exercise TP4/8 or graph replay. Use a compatible
reviewed larger model and the separate serving/numerical matrix for those.
Repeat both TP1 and TP2 architecture-model profiles on gfx90a with an independently
built compatible runtime and --arch gfx90a. MI250 is an architecture
isolation/fallback target, not a built-in QR-eligible architecture.
For built-in CDNA QR, use a reviewed gfx942 or gfx950 TP2 environment
with --profile cdna-qr --arch <matching-arch> --devices 2 --tp 2
--peer-qualified --model-dir "$MODEL_DIR". CDNA wheel/ABI qualification
is separate from the gfx1030-specific installer lock.

Use external job supervision/containment for long GPU tests, preferably a
disposable dedicated VM or correctly configured cgroup service. The
per-suite timeout stops the pytest command and fails the gate; it does not
guarantee that arbitrary crashed GPU descendants are reaped. Inspect and
confirm cleanup before reusing devices; never invoke a global GPU sweep.

## Verdicts and evidence

The runner requires a new private report directory, rejects dirty or changed
checkouts, uses one JUnit file and a separate pytest-hook audit per suite, and writes
summary.json with profile,
source/tree SHA, Python, installed runtime information, selected suites,
counts, timing and PASS/FAIL. Pytest 9 may report successful unittest
subtests in the JUnit summary count without emitting separate testcase
elements. The driver independently records collected cases, executed primary
cases, passing subtests and nonpassing subtests from real pytest hooks.
Collection and execution identities must agree; each declared test module
must be represented in the XML, and duplicate JSON keys are rejected.
Old reports without collected_cases must be regenerated. Only an exactly
reconciled count is accepted; primary testcases and observed subtests are
reported separately, and nonpassing subtests are fatal. Older pytest
versions that aggregate subtests into primary cases record zero separate
subtests. Missing test files, pytest collection errors, missing audit
records, empty/invalid/inconsistent reports, failed tests, XPASS,
unexpected skips and xfails fail the gate. One explicitly documented ALU SPP/FP32 unsupported
parameter is permitted as an expected skip only in the ALU attention suite.
Intentional core/companion and legacy-route selections are recorded, not
silently counted as passed tests. A passing profile is not a release verdict.

Archive all applicable reports, the approved dependency and model manifests,
GPU identity and topology evidence, build/ABI records and benchmark logs for
one reviewed release candidate. Run actual TLS/authenticated serving and
graceful shutdown, deterministic text generation and prefill/decode
throughput tests on each supported hardware family. Report untested
architectures, TP groups, and optional companions as unqualified.

A completed Correction 11 requires an actual passing hosted CPU run and
retained evidence tied to its reviewed revision, plus the repository owner
settings verification described above. Until those checks are recorded,
Correction 11 is implemented but not fully qualified. The installed-runtime
and physical GPU profiles remain separate release gates under Correction 15.
Use [the final execution plan](R2O_FINAL_QUALIFICATION.md) and
`tools/r2o_qualification.py` for the approved scope, complete raw profile
reports, paired performance gates and owner-reviewed evidence inventory.
Do not publish on the strength of the CI configuration alone.


### Research-only transitive dependency resolution

The publisher inventory workflow also emits r2o-dependency-closure.json,
a bounded metadata graph comparison. A successful workflow is only proof
that the report was produced; inspect each scenario status. The historical
Torch/Triton waiver is simulated in memory solely for comparison. No
release pin or approval is changed. See R2O_PREQUALIFICATION_RESEARCH.md.
