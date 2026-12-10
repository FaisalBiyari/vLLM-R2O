# Correction 15 — final clean-room qualification and execution plan

**Status: release blocked pending candidate-specific evidence.** This is the
single ordered handoff for the maintainer and authorized lab operator. All
earlier correction documents remain the detailed procedures linked below.
No result in this document is a claim that physical tests have run.
The [prequalification research](R2O_PREQUALIFICATION_RESEARCH.md) records
observed publisher metadata and the additional dependency decision to resolve
before freezing the release candidate.

Do not change production services, kernel/PCI isolation, existing tags or
visibility, use sudo to bypass tests, install unapproved dependencies, or
force unsupported native routes. Use disposable unprivileged environments,
exclusive GPU ownership, approved inputs and private evidence storage.
Stop on failure; report FAIL or NOT RUN, not a fabricated pass. Separate
raw evidence from any public summary. Do not commit private reports, model
paths, host names, IP addresses, credentials, hardware serials or binaries.

## 1. Reconcile the correction gates

| Correction | Required final evidence |
| --- | --- |
| 1 Native validation | [Native checks](R2O_NATIVE_VALIDATION.md): built HIP operators, invalid tensors, device/dtype/shape boundaries, no memory faults. |
| 2 Buffers and graphs | [Graph safety](R2O_GRAPH_SAFETY.md): distinct outputs, lifetime/concurrency, eager and captured replay; GPTQ native graph opt-in stays off unless independently qualified. |
| 3 Numerics | [Numerical validation](R2O_NUMERICAL_VALIDATION.md): independent FP64/FP32 references, edge cases, state and logits. |
| 4 ALU compatibility | [ALU compatibility](R2O_ALU_COMPATIBILITY.md): separately approved optional companion, decode ABI 3/integration ABI 1, eligibility and safe fallback. |
| 5 QuickReduce | [Collectives](R2O_QUICKREDUCE.md): default-off external gfx1030 FP16 FP, ABI 1, directed peer/atomics, TP2/4 only, RCCL graph/fallback; no legacy serving AR. |
| 6 Architecture | [Hardware detection](R2O_HARDWARE_DETECTION.md): physical identity, visibility ordering, selected/current devices, architecture isolation and non-gfx1030 model fallback. |
| 7 Environment | [Environment policy](R2O_ENVIRONMENT_POLICY.md): unset/empty/true/false, explicit override precedence; preserve six tuned compute requests and explicit HSA control. |
| 8 Triton | [Triton selection](R2O_TRITON_SELECTION.md): pinned compiler, actual selected kernels, dense/packed GDN numerics and replay, fallback. |
| 9 Installer | [Installation security](R2O_INSTALLATION_SECURITY.md): reviewed exact lock, wheel-only closure, hash/origin and check-only/default clean install, failed-venv isolation. |
| 10 Serving | [Serving security](R2O_SERVING_SECURITY.md): real API auth, bind policy, TLS, process ownership, lifecycle and cleanup. |
| 11 CI | [CI policy](R2O_CI.md): exact HEAD hosted offline and tree-reproduction pass; retained artifact and verified administrative settings. |
| 12 Porting | [Porting](R2O_PORTING.md): authenticated independent upstream clone, exact base/target trees and patch digest; not merely CI fixtures. |
| 13 Licensing/privacy | [Release audit](R2O_PUBLIC_RELEASE_AUDIT.md): all reachable history/refs and historical assets, secret/privacy disposition, exact source/binary SBOM, third-party rights and governance. |
| 14 Release integrity | [Build handoff](R2O_RELEASE_BUILD_HANDOFF.md): approved dependency lock, independent builds, wheel metadata and native ABI, signed exact release inventory. |

The last observed pre-Correction-15 candidate (a5736f215bc125ecc5c0fd95c63e0abecf4c72bb,
tree b74998e6d1f98e7b3ac3ebd55ac32d8ab1a002fd) passed hosted run 48408762109
including offline regressions, full-tree reconstruction and sanitized
artifact upload. The GitHub-reported artifact SHA-256 was
e645a3fa45a8db9c66124a2152c38107b39beeef4fc1cef5b676afb365626ab9.
These are historical source-level observations; repeat on the immutable
candidate. No approved release lock or physical qualification is implied.

## 2. Approve the scope before executing

The minimum candidate plan deliberately requires physical W6800X/gfx1030
core qualification and MI250/gfx90a isolation. It does **not** certify all
Navi 21 products by inference. The owner approves the exact scopes before
testing and independently retains the scope list. Do not silently narrow it
to get a pass; missing hardware blocks the intended claim. Additional cards
not covered by this plan (including W6900X and RX 6800/6900 variants) remain
target-family candidates, not qualified products. Any new marketed
configuration requires an explicit extension of the matrix.

| Physical group | Scope | Required runs |
| --- | --- | --- |
| Radeon Pro W6800X, gfx1030 | baseline | Runtime-policy on two devices; core, Triton; architecture-model TP1/2; managed serving/model correctness and performance TP1/2/4. |
| W6800X Duo, gfx1030 | w6800x-duo | Repeat complete RDNA matrix on this actual board topology (two dies are two logical devices); TP4 requires two qualified boards or an explicitly documented grouping. |
| Radeon Pro V620, gfx1030 | v620 | Repeat RDNA matrix on its actual topology; use RCCL without peer/atomic proof. |
| MI250, gfx90a | baseline | Independently built CDNA runtime, runtime-policy, architecture-model TP1/2, serving and RCCL fallback at TP1/2/4/8 using compatible models; four dual-die MI250 modules provide eight logical devices if inventory confirms. |
| ALU companion | alu | Rebuild/verify separately; ALU profile and absent/incompatible/unsupported fallback on every selected RDNA group. |
| External gfx1030 QR | gfx1030-qr | Only W6800X qualified XGMI TP2 and TP4 cliques, eager FP16 FP, separate peer/atomic and module ABI evidence. No V620/Duo QR claim from these tests. |
| MI300-class gfx942 | gfx942-qr | Separate approved CDNA build; runtime/model/serving TP1/2 plus built-in QR TP2, directed peer/atomics. |
| gfx950 | gfx950-qr | Same independent process for actual gfx950 TP2; cannot substitute gfx90a or spoof. |
| Native GPTQ graph | gptq-graph | Separate eligible graph/native ownership and memory tests for every selected RDNA group. |
| MTP2 performance | mtp2 | Additional paired TP4 benchmarks for every selected RDNA group with a compatible reviewed model. |
| 240K-plus context | long-240k | Actual long-context correctness, capacity and stability for every selected RDNA group; no claim based on a configured maximum. |

Physical baseline and optional feature scopes are distinct: a passed core
wheel cannot qualify ALU, QR, graph GPTQ, MTP or 240K context. The historical
W6800X TP4 51.5 tok/s result is a comparison point only with identical
historical model/dtype/context/MTP2/backend and safe reproducibility.

Use the dependency-free planner to list the required gate IDs. For example,
if the owner chooses V620, Duo, ALU and MTP2 (not an automatic approval):

```bash
python3 -I -B tools/r2o_qualification.py plan --scope v620 --scope w6800x-duo --scope alu --scope mtp2
```

The owner may add the other scope switches only if actually claiming those
features. Keep unselected optional paths off or clearly unqualified in the
release claims. Retain the chosen arguments unchanged for the final check.

## 3. Phase A — repository and dependency preparation (CPU, no GPU needed)

1. Confirm repository settings using [governance](R2O_REPOSITORY_GOVERNANCE.md)
   and [CI policy](R2O_CI.md). Record actual actions policy, external
   contributor approval, fork token/secret restrictions, collaborators,
   deploy keys, rulesets and branch/tag protection; owner direct-commit
   access must not allow unauthorized changes. Enable private vulnerability
   reporting before publication. CODEOWNERS alone is not enforcement.
2. Use a fresh authenticated full mirror and a separate authenticated
   upstream clone following [public-release audit](R2O_PUBLIC_RELEASE_AUDIT.md)
   and [porting](R2O_PORTING.md). Run git fsck, enumerate refs and scan all
   reachable history, tracked files and historical assets with reviewed
   tools. Resolve real secrets by rotation/revocation and owner-approved
   remediation; review private infrastructure strings separately, including
   logs and old releases. Confirm exact provenance and license compatibility
   and source SBOM. No history rewriting or deletion without explicit owner
   approval.
3. Prepare the actual complete dependency wheel closure on isolated Linux
   x86_64 CPython 3.12 with approved tools. Required gfx1030 stack:
   ROCm 10.1.0; torch 2.13.0+rocm10.1.0; torchvision
   0.28.0+rocm10.1.0; torchaudio 2.11.0+rocm10.1.0; AMD Triton
   3.8.0+git669b31ac.rocm10.0.0; wheel 0.48.0; pybind11 3.0.4.
   Include all required SDK, build, runtime, extras and transitive wheels.
   Follow [build handoff sections 1–2](R2O_RELEASE_BUILD_HANDOFF.md) exactly
   for acquisition, independently approved SHA-256, metadata closure and
   check-only; review any precise Torch/Triton exception. No unreviewed
   fallback to a different package or invented digest.
4. Submit the reviewed lock for owner-approved commit at
   requirements/r2o-install-lock.json. No lock ships at the start of this
   plan. After all source/lock changes are merged, independently obtain the
   final full commit/tree from the owner. Select that immutable candidate
   and repeat source/CI/privacy/license gates; do not combine prior runtime
   reports with a new candidate. Use the same commit for every gate.

Set SRC, REVIEWED_R2O_COMMIT, REVIEWED_R2O_TREE, PREP_PY and approved scope
from the independent owner review. Do not derive the expected identities
from the received checkout or report. On the fresh clean checkout:

```bash
set -euo pipefail
umask 077
test "$(git -C "$SRC" rev-parse HEAD)" = "$REVIEWED_R2O_COMMIT"
test "$(git -C "$SRC" rev-parse 'HEAD^{tree}')" = "$REVIEWED_R2O_TREE"
test -z "$(git -C "$SRC" status --porcelain)"
EVIDENCE=$(mktemp -d /tmp/r2o-final.XXXXXXXX)
cd "$SRC"
"$PREP_PY" -I -B tools/run_r2o_ci.py --check
"$PREP_PY" -I -B tools/run_r2o_ci.py --plan
"$PREP_PY" -I -B tools/run_r2o_ci.py --profile offline --revision "$REVIEWED_R2O_COMMIT" --report "$EVIDENCE/local-cpu"
"$PREP_PY" -I -B tools/r2o_port.py --repo "$SRC" export --revision "$REVIEWED_R2O_COMMIT" --output "$EVIDENCE/port"
```

Verify the exported patch on the independently obtained pinned upstream
clone with the separately retained expected patch SHA-256 and tree. For
hosted CI confirm matching HEAD, all required steps, exact artifact name
and attempt; download and independently hash the sanitized ZIP, verify
its summary and seven JUnit reports, retain before expiry. Follow
[R2O_CI.md](R2O_CI.md) if dispatch is required. The local export is not an
independent network-acquired base. Archive full source audit and settings
evidence privately.

## 4. Phase B — clean-room builds and ABI (separate RDNA/CDNA)

For gfx1030 use [build handoff sections 2–5](R2O_RELEASE_BUILD_HANDOFF.md).
Start with approved wheelhouse and lock, artifact-only validation and
fresh core installation with --skip-alu. Repeat the ordinary committed
default install in a separate fresh venv; verify the exact wheel,
version, license notices, RECORD, native ELF/code objects, loaded paths,
symbols, dependency checks and wheel-audit.json/native-abi.json. Build
independently twice with identical approved inputs and investigate binary
differences. Do not claim bitwise reproducibility unless hashes match.
Test optional ALU in another fresh venv, including its source provenance,
GPL/Apache obligations, binary hash and ABI. Test absent, incompatible and
unsupported-input fallback in the core/negative environments. For QR,
build the exact native module, verify ABI 1 and its independently approved
hash; never copy an old .so into the fresh environment.

For MI250/gfx90a and optional gfx942/gfx950 **do not use the gfx1030-only
installer, lock, stamped wheel or HSA override**. The current verified
installer's native ABI gate is RDNA-specific. Create an independently
reviewed target-specific dependency closure, offline build environment and
fresh venv, using the same candidate checkout and the approved ROCm SDK
and target-specific wheels. Resolve target availability first; do not
assume gfx1030 pins have compatible CDNA artifacts. Use approved matching
Python/torch/Triton, no unpinned downloads or native RDNA flags. In a
disposable clean source worktree with matching approved build tools, use
the upstream source build mechanism with explicit target, for example:

```bash
# Set ARCH to the actual approved target (gfx90a, gfx942 or gfx950).
# CDNA_VERSION uses the distinct version below for the exact reviewed source.
CDNA_VERSION="0.34.1.dev0+r2o.0.12.1.rc1.cdna.$ARCH.g${REVIEWED_R2O_COMMIT:0:12}"
# PY_BUILD is the approved target-specific build venv Python.
# OUT is a new private output directory outside the disposable checkout.
env VLLM_TARGET_DEVICE=rocm VLLM_USE_PRECOMPILED=0 VLLM_VERSION_OVERRIDE="$CDNA_VERSION" VLLM_ROCM_GFX1030_WVSPLITK=0 PYTORCH_ROCM_ARCH="$ARCH" CMAKE_ARGS="-DFETCHCONTENT_FULLY_DISCONNECTED=ON -DVLLM_GPU_ARCHES=$ARCH" "$PY_BUILD" -s setup.py bdist_wheel -d "$OUT"
```

This is a **manual qualification recipe**, not a verified CDNA installer or
an authorization to change the release manifest profile. Confirm approved
local build inputs, exact version/tags, source/tree and lock, ELF/code
objects, torch/HIP/Triton version, import/symbol verification, wheel
origin/RECORD/license and native dependency SBOM. Install only the audited
wheel and approved dependencies in a new target-specific venv (no editable
or source-shadowed install), with network denied during build/install.
Record the independent runtime build and install evidence, including
source-commit.txt, source-tree.txt, dependency-lock.json, its lowercase
SHA-256 in dependency-lock.sha256, the exact wheel under wheels/, and
qualification-runtime.json. The last JSON must contain schema: 1,
status: CDNA_BUILD_REVIEWED, reviewer (authorized reviewer), arch,
revision, tree, lock_sha256, version, wheel (basename), wheel_sha256,
native_sha256 (actual installed vllm/_rocm_C.abi3.so SHA-256).
Only after actual independent build/ABI/RECORD review, write the
INSTALL_COMPLETE marker exactly as five lines, in order:
source=<revision>, lock=<lock SHA-256>, alu=none, wheel=<wheel SHA-256>,
native_abi=<qualification-runtime.json SHA-256>. Each is a separate
key=value line with no surrounding spaces. Use --runtime-record as
documented in R2O_CI.md; never create records merely to bypass checks. A CDNA
qualification wheel is lab evidence only; no distribution through the
gfx1030 manifest without a separately reviewed CDNA release profile.

## 5. Phase C — physical GPU inventory and test execution

For every actual test group, capture GPU card/die models, PCI IDs and
physical BDF mapping (private), OS/kernel, ROCm/torch/Triton, clocks,
power/temperature, available HBM/VRAM, ECC (where supported), bare metal
or passthrough/VM ownership, xGMI/PCIe topology, visibility and directed
peer-access **and peer-atomic** validation for QR. Use approved
rocm-smi/amd-smi, rocminfo, lspci, PyTorch/HIP, and independent peer tests;
record tool versions and exit statuses. Do not infer native atomics
from link bandwidth, a switch, or a positive peer access flag.
Reserve GPUs; avoid other load and production devices. Baseline has no
HSA_OVERRIDE_GFX_VERSION* in the environment. For an explicitly compatible
override, use a separate reviewed test matrix and document the actual
physical identity; never spoof MI250 to gfx1030. The runner rejects
inherited HSA spoof for installed-runtime baselines.

Use a reviewed local read-only model snapshot of Qwen/Qwen2.5-0.5B-Instruct
for the architecture-model profile. Record exact model revision, config,
tokenizer and every safetensors SHA-256. No remote code/downloads.
This fixture supports TP1/2, not TP4/8. The new TP2 test checks every
rank's effective architecture/backend, runs a real communicator FP16
sum against an exact reference, verifies input ownership and requires
the actual QR/custom route to be unavailable and the RCCL fallback
agreed. It compares greedy tokens and log probabilities with explicit
stock TRITON_ATTN. It is eager-only; graph/TP4/8/model-level production
tests remain separate.

For each selected RDNA group, set PY to the exact qualified installed venv
Python, MODEL_DIR to approved local snapshot and each MASK to the actual
exclusive device group. Run from SRC; each report path must be new. Example
for the W6800X base group (replace masks with reviewed actual ordinals):

```bash
ROCR_VISIBLE_DEVICES=0,1 "$PY" -I -B tools/run_r2o_ci.py --profile runtime-policy --revision "$REVIEWED_R2O_COMMIT" --report "$EVIDENCE/w6800x-runtime"
ROCR_VISIBLE_DEVICES=0,1 "$PY" -I -B tools/run_r2o_ci.py --profile gfx1030-core --arch gfx1030 --devices 2 --revision "$REVIEWED_R2O_COMMIT" --report "$EVIDENCE/w6800x-core"
ROCR_VISIBLE_DEVICES=0,1 "$PY" -I -B tools/run_r2o_ci.py --profile gfx1030-triton --arch gfx1030 --devices 2 --revision "$REVIEWED_R2O_COMMIT" --report "$EVIDENCE/w6800x-triton"
ROCR_VISIBLE_DEVICES=0 "$PY" -I -B tools/run_r2o_ci.py --profile architecture-model --arch gfx1030 --devices 1 --tp 1 --model-dir "$MODEL_DIR" --revision "$REVIEWED_R2O_COMMIT" --report "$EVIDENCE/w6800x-model-tp1"
ROCR_VISIBLE_DEVICES=0,1 "$PY" -I -B tools/run_r2o_ci.py --profile architecture-model --arch gfx1030 --devices 2 --tp 2 --model-dir "$MODEL_DIR" --revision "$REVIEWED_R2O_COMMIT" --report "$EVIDENCE/w6800x-model-tp2"
```

For ALU scope repeat gfx1030-alu on every selected RDNA group using the
independently qualified companion venv, exact two-device mask, --arch
gfx1030 --devices 2 and unique report. Capture positive native engagement,
core-only fallback, incompatible/missing companion and unsupported
attention inputs, packed GDN and graph paths. For optional QR scope use
the exact approved --qr-module, --qr-sha256, --model-dir, --peer-qualified
and TP2/TP4 masks following R2O_CI.md; before each group run peer/atomic
qualification, then test native vs RCCL/FP64 and missing-module fallback.
No QR TP8, no compressed/BF16 gfx1030 QR, no captured QR; keep legacy
custom AR off. For a topology without peer atomics, prove ordinary RCCL
fallback; do not run unsafe native experiments.

For MI250 set CDNA_PY and CDNA_RECORD to the reviewed matching installed
runtime and independent build record, then run:

```bash
ROCR_VISIBLE_DEVICES=0,1 "$CDNA_PY" -I -B tools/run_r2o_ci.py --profile runtime-policy --runtime-record "$CDNA_RECORD" --revision "$REVIEWED_R2O_COMMIT" --report "$EVIDENCE/mi250-runtime"
ROCR_VISIBLE_DEVICES=0 "$CDNA_PY" -I -B tools/run_r2o_ci.py --profile architecture-model --arch gfx90a --devices 1 --tp 1 --runtime-record "$CDNA_RECORD" --model-dir "$MODEL_DIR" --revision "$REVIEWED_R2O_COMMIT" --report "$EVIDENCE/mi250-model-tp1"
ROCR_VISIBLE_DEVICES=0,1 "$CDNA_PY" -I -B tools/run_r2o_ci.py --profile architecture-model --arch gfx90a --devices 2 --tp 2 --runtime-record "$CDNA_RECORD" --model-dir "$MODEL_DIR" --revision "$REVIEWED_R2O_COMMIT" --report "$EVIDENCE/mi250-model-tp2"
```

Additionally exercise actual TP4/8 MI250 groups with a verified model whose
head geometry fits those TP counts; run FP16 and BF16, eager and graph
replay, varying masks and rank order, independent collective FP64 sums and
model generation against stock. Capture RCCL path traces and absence of
gfx1030/ALU and QR native routes; a log label or successful startup is
insufficient. If claiming gfx942 or gfx950 QR, repeat target-specific
build/runtime/model tests and cdna-qr --arch matching target --devices 2
--tp 2 --peer-qualified --model-dir reviewed snapshot; actual native
dispatch, numerics, graph RCCL and MP/Ray tests must pass. MI250 cannot
qualify either QR scope.

Run the relevant upstream ROCm non-regression suites listed in
[R2O_HARDWARE_DETECTION.md](R2O_HARDWARE_DETECTION.md) on matching compiled
targets, including selected/current device and mixed-order cases if
available. Do not run RDNA-specific operators on incompatible CDNA targets.
If mixed hardware is unavailable, document that limitation and do not
claim heterogeneous TP support. Run explicit environment precedence and
disabled switches; test the six tuned compute presets individually where
eligible. Retain native kernel trace/dispatch evidence and the raw runner
summary.json plus each suite XML and independent subtests.json, including
collected_cases and matching primary execution counts. Regenerate older
reports rather than relabeling them. All
profiles must have complete required cases, no failure/error/XPASS or
unexplained skip; only the named SPP unsupported skip is accepted by CI.
Inspect cleanup after every profile or timeout; do not globally kill GPU
processes.

## 6. Numerical and serving acceptance

The kernel acceptance limits below are existing test contracts, not measured
candidate results. Do not loosen them after observing failures.

| Check | Required comparison |
| --- | --- |
| GPTQ/FP16 GEMM | Independent FP64 reference, atol/rtol 0.003; exact cancellation counterexamples; FP32 split-K accumulation and single final rounding. |
| BF16 GEMM | atol/rtol 0.012. |
| FP16/BF16 attention | 0.003 / 0.015; valid page layouts, GQA masks, NaN tails, irregular lengths, unsupported-input fallback. |
| Gemma | atol 0.002, rtol 0.001; exact saved residual. |
| GDN | Existing test-local output/state tolerances; recurrent state atol 0.0005, rtol 0.003; packed boundaries and repeated state updates. |
| Collectives | FP16 0.005, BF16 0.032 against FP64 plus RCCL; exact small integer/representable sums; finite outputs, unchanged inputs, no hang/fault. |
| Model/graph | Existing log-probability comparator and deterministic known-answer prompts, exact output length, eager vs graph and candidate vs stock/approved baseline; no unexplained token/logit/perplexity drift or nonfinite values. |

In addition to the targeted suites, run multiple seeds, FP16/BF16 and
reviewed GPTQ models where eligible, short/long context, mixed prefill/decode,
variable batch and concurrency, greedy generation, model-level logits/
perplexity on a fixed reviewed corpus, tool calls and reasoning parser
output. Record per-case max absolute/relative error, expected/actual
routes, all failures/skips, exact model/checkpoint hash and tested limits.
Native GPTQ graph remains off in supported serving unless the separate
scope passes repeated captured output ownership, replay, concurrency and
memory-lifetime tests. No nonfinite reference outputs may become finite
silently or finite reference outputs become nonfinite unexpectedly.
Any correctness discrepancy requires explanation and review, not a wider
tolerance.

Use the managed serving procedure on each selected architecture where the
preset is supported; on CDNA use a compatible reviewed direct launch
configuration rather than the RDNA-specific tuned preset. Use an isolated
unprivileged account, private local endpoints, no real sensitive prompts.
For gfx1030 use VENV, MODEL, TP, GU, PORT and R2O_STATE_DIR from the
approved setup, launch with bash serve.sh --detach, use the same state/port
for status/logs/stop, and inspect owned process identity. Verify default
localhost, explicit remote opt-in only with reviewed auth/TLS, unauthenticated
negative and authorized positive API calls, malformed/missing key handling,
tool calls, reasoning, graceful stop/restart, crash cleanup, concurrent
start and unrelated-process safety. Follow R2O_SERVING_SECURITY.md for
actual authenticated TLS procedure; never expose an unqualified test
server. Use manual evidence rows for model/serving and graph gates.

## 7. Paired performance acceptance (proposed release policy)

Owner must approve these thresholds before measurement. They are a
conservative non-regression gate, **not measured speedup claims**.
For each matrix performance gate run each listed TP with four cases:
1024 input tokens or at least 16384 input tokens, 512 output tokens,
concurrency 1 or 4. Use a model/context that actually fits the group.
For MTP2 repeat TP4 with MTP=2 on a compatible reviewed checkpoint; for
ordinary gates MTP=0. Run additional 240K+ correctness/long-context
stress separately only for the optional claim. Do not substitute the
small architecture-model fixture for production-like performance.

For every case compare pinned stock upstream (62d4bc3c7e33b1b6c906e233e6af2d3506c482ca)
against candidate under matched conditions. If stock cannot execute on
that exact hardware, document the reason and obtain prior owner approval
to use same-candidate source with optimization switches disabled; label
it same-source-disabled, never claim stock speedup. Measure historical
R2O 0.11/0.12 only if safely reproducible with identical inputs. Record
the historical result separately; report any meaningful regression
against the historical reference even when the required comparison passes.

Pin exact workload/config/model hashes, dtype, quantization, TP, actual
attention backend, hardware/masks, context, batching, scheduler, graph/
eager, MTP, clocks, power, software and workload generator; separate
warmup (at least three warmup requests per condition, stable temperature/
clocks) from measurement. At least five paired measured repetitions per
case, interleaved baseline/candidate with the same request set and fixed
lengths (ignore EOS only for synthetic fixed-length performance).
Use enough requests for latency distributions (at least 100 per measured
repetition recommended); save request-level evidence, error counts and
server-side profiler/counters. Measure prefill and decode separately;
do not equate aggregate output throughput with per-request decode or
derive prefill speed from TTFT without accounting for queue/network time.

Per case compare medians of the paired repetitions: prefill, decode and
aggregate throughput must each be at least 95% of baseline; TTFT p50/p95,
inter-token p95, end-to-end p95 and peak device VRAM must each be at most
110% of baseline. Each measured repetition must complete all requests and
exact fixed-length output tokens with no errors, hangs, OOM, GPU reset,
unexpected fallback or data corruption. Report variance and raw
distribution, sustained thermal/clock behavior, and any unstable run;
repeat only after identifying the reason and retain failures. If a known
safety fix exceeds a bound, record FAIL and request a separately reviewed
policy change before a new candidate; never relabel a failed run. No
performance result overrides correctness, ABI, peer or privacy gates.

## 8. Phase D — private evidence assembly and owner decision

Create a flat private evidence directory with unique safe filenames for
all copied report members. Keep a distinct index JSON outside it. For
every gate in the plan, record PASS/FAIL/NOT RUN and evidence SHA-256;
only PASS is accepted by the completeness checker. A manual gate requires
its candidate-bound JSON attestation first, with at least one underlying
actual evidence attachment. Attestation fields: revision, tree, gate,
status, reviewer, checks (specific checks/outcomes and dispositions).
For each profile gate the first file is the actual runner summary.json,
then the raw suite XML and matching subtests.json in profile suite order,
then additional physical/ABI evidence. Do not alter the raw reports to
make them pass. Each benchmark gate has the typed report below first and
at least one raw measurement/log attachment. Each file reference is
{"file":"unique-name.ext","sha256":"actual-lowercase-64-hex-digest"}.

Index structure (illustrative shape, not actual evidence):

```json
{
  "schema": 1,
  "revision": "<full-reviewed-commit>",
  "tree": "<full-reviewed-tree>",
  "scope": ["v620", "alu"],
  "gates": {
    "<each-gate-from-plan>": {
      "status": "NOT RUN",
      "evidence": []
    }
  }
}
```

For performance gate reports use top-level revision, tree, gate,
baseline_kind (stock-upstream or same-source-disabled), baseline_revision,
candidate_wheel_sha256, candidate_lock_sha256, candidate_native_sha256
and cases object. Cases must cover every tpN-short-single,
tpN-short-load, tpN-long-single and tpN-long-load for the gate's TP list.
Each case contains workload_sha256, baseline_config_sha256,
candidate_config_sha256 (distinct exact config digests), prompt_tokens,
output_tokens, concurrency, baseline and candidate arrays (five or more
paired repetitions). Each repetition contains numeric positive finite
prefill_tok_s, decode_tok_s, throughput_tok_s, ttft_p50_ms, ttft_p95_ms,
itl_p95_ms, e2e_p95_ms, peak_vram_bytes and integer requests, completed,
generated_tokens, errors. Peak VRAM is maximum per-device used bytes
under the same measurement method. Use prompt/output token counts
verified by the pinned tokenizer, not character lengths. The checker
does not generate these values; derive from real measured evidence and
independently review methodology, matching configs and raw logs.

Run with the independently approved identities and scope arguments (same
example scope as above, adjust to the actual approved scope):

```bash
"$PREP_PY" -I -B "$SRC/tools/r2o_qualification.py" check --revision "$REVIEWED_R2O_COMMIT" --tree "$REVIEWED_R2O_TREE" --scope v620 --scope w6800x-duo --scope alu --scope mtp2 --index "$PRIVATE_INDEX" --evidence-dir "$PRIVATE_FLAT_EVIDENCE"
```

EVIDENCE_COMPLETENESS_PASS checks candidate/scope binding, gate set,
report digests, runtime architecture/count/TP and exact artifact identity fields, suite selection and
raw JUnit/subtest evidence, typed paired benchmarks and manual attestation
presence. It is **not** proof of authenticity, actual physical hardware,
supply-chain trust, correctness of manual evidence, signatures or owner
authorization. The operator and owner must independently review the raw
evidence; the tool cannot establish truth from an attestation or hash.
Use separate private directories and controlled permissions; do not run
against arbitrary untrusted shared filesystem contents.

Return one private consolidated qualification report with candidate
commit/tree, exact approved scope, PASS/FAIL/NOT RUN for every matrix gate,
blockers and proposed remediation, hardware/TP/dtype/backend coverage,
CPU run/artifact digest, independent port/lock/build/ABI/model hashes,
numerical/benchmark comparisons, owner settings, secret/license/SBOM
dispositions and sanitized evidence inventory. Leave all untested cards
and optional configurations explicitly unqualified. If any mandatory
gate fails, stop and correct; if source changes, select a new candidate
and rerun candidate-dependent gates.

Only after the owner accepts all applicable results may the owner select
an unused immutable signed candidate tag, sign the exact manifest and
verify signature fingerprints/peeled commit and actual downloaded bytes
per [release integrity](R2O_RELEASE_INTEGRITY.md) and
[build handoff section 6](R2O_RELEASE_BUILD_HANDOFF.md). Verify public-safe
assets and exact release claims before changing visibility or publishing.
Do not ship CDNA artifacts under the RDNA-only manifest profile. Historical
tags/draft assets stay unchanged unless separately authorized.

## Pre-qualification assurance updates

The additional hosted source audit is preliminary evidence only; see
[R2O_CI.md](R2O_CI.md) and the mandatory [release audit](R2O_PUBLIC_RELEASE_AUDIT.md).
Source fixes and audit-tool changes after Correction 15 require a new
immutable candidate identity after the approved lock is committed. Do not
carry passing evidence from a different commit/tree into the final bundle.


## Pre-signing consistency gate (Phase 20)

Use the exact distributable RDNA wheel across every RDNA qualification
profile and performance gate. Independently rebuilt wheels may differ;
do not use results from another build to approve the distributed bytes.
If a separate ALU environment rebuilt a different vLLM wheel, install and
audit the exact candidate wheel with the approved companion and repeat the
applicable tests. CDNA remains a separate reviewed build per architecture.

In addition to the existing attestation fields, record these machine-read
identities on the first JSON attestation for each listed manual gate:

- dependency-lock: lock_sha256.
- core-clean-install, binary-abi-sbom, mi250-build-abi and optional
  gfx942-build-abi/gfx950-build-abi: wheel_sha256, lock_sha256, native_sha256.
  native_sha256 is the installed vllm/_rocm_C.abi3.so digest.
- alu-build-abi-license: companion_sha256.
- gfx1030-qr-build-abi: qr_sha256.
- candidate-asset-review: manifest_sha256, lock_sha256, wheel_sha256.
  Create the manifest first; keep this private attestation outside the
  distributable assets, so there is no circular digest.

After the owner independently reviews the exact manifest and private
qualification index digests, run the pre-signing gate in
[R2O_RELEASE_BUILD_HANDOFF.md](R2O_RELEASE_BUILD_HANDOFF.md).
A preflight consistency pass binds the approved lock committed in the
candidate, exact release asset inventory and private evidence, including
architecture-specific runtime and benchmark wheel/lock/native hashes and
optional ALU/QR scope. It is not authorization, signing, attestation
authenticity, or publication approval. Do not publish its private packet.

### Owner governance evidence helper

Include the candidate-bound read-only governance observation from
[repository governance](R2O_REPOSITORY_GOVERNANCE.md) with the private
owner-settings attestation. Resolve every FAIL/NOT_RUN/REVIEW_REQUIRED
item through authorized owner review; do not reinterpret API denial
as a safe empty configuration. Never widen an Actions token or change
repository visibility to obtain a passing observation.
