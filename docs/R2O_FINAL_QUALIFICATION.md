# Final qualification — Correction 15

This checklist is for the maintainer or an authorized lab operator. Do not
publish a release, move tags, modify live inference servers, change kernel
or PCI isolation settings, install unapproved software, or run as root
solely to pass a gate. Use isolated disposable environments, sufficient
space, exclusive GPU ownership and reviewed inputs. Record FAIL or NOT
RUN explicitly. All tests for one candidate must identify its exact commit
and tree. Keep raw evidence private and provide sanitized summaries.

## 1. Administrative and source qualification

Confirm GitHub Actions is enabled; selected GitHub-owned actions only;
SHA pins required; read-only tokens; no Actions PR approval; appropriate
external contributor approval and fork secret restrictions. Review
collaborators, deploy keys, rulesets and branch/tag protections. Retain
owner direct-commit access without permitting unauthorized changes.
Enable private vulnerability reporting before publication. Record the
actual settings; CODEOWNERS does not prove enforcement.

On an authorized host, clone the repository without shallow/partial
options, select the exact reviewed candidate, and verify clean source.
Use the CPU gate and port tool from R2O_CI.md and R2O_PORTING.md.
Export the candidate patch and manifest; independently reconstruct
against the pinned base in a separate trusted upstream clone. Retain
the expected target tree and patch SHA-256 outside the received bundle.
Review the entire history, branches/tags, tracked-tree privacy and
third-party notices using [the public-release audit](R2O_PUBLIC_RELEASE_AUDIT.md).
Record scanner versions and findings (redacted), owner disposition of old
releases/refs, and exact source/binary SBOMs. This is a mandatory gate.
Do not upload raw secret matches. Review historical draft assets too.
Resolve genuine findings before public release.

## 2. Clean build and dependency qualification

On an isolated Linux x86_64 CPython 3.12 gfx1030 machine, assemble a
complete, independently reviewed wheel closure per R2O_INSTALLATION_SECURITY.md.
Verify exact AMD ROCm 10.1.0, torch 2.13.0+rocm10.1.0, torchvision 0.28.0,
torchaudio 2.11.0, AMD Triton 3.8.0+git669b31ac.rocm10.0.0, and all build
and transitive dependencies. Do not substitute newer packages or disable
dependency checks to fix resolution. Review any precise torch/Triton
exception, if required. The reviewed lock must be committed to
requirements/r2o-install-lock.json before selecting the final candidate.
No lock currently ships; do not manufacture one from arbitrary hashes.
Follow [R2O_RELEASE_BUILD_HANDOFF.md](R2O_RELEASE_BUILD_HANDOFF.md) for
approved acquisition, metadata-only closure, independent builds, artifact
identity/ABI reports and exact owner-signed release manifest.

Use a new venv path for each clean install. First perform --check-only
with the exact lock and wheelhouse, then run install-r2o.sh with --skip-alu
for a core build. Repeat with the separately qualified ALU companion wheel
and independently approved SHA-256 in another fresh venv. Activate and
run verify-r2o.sh --core-only / full profile as appropriate. Preserve the
installer's build and wheel audit reports; independently validate native
symbols, extension architecture, version metadata, imported file paths,
runtime versions and dependency closure. Verify actual wheel license files,
SBOM, artifact hashes and build provenance, including installed wheel
origins and matching wheel-audit.json/native-abi.json. Never reuse a failed venv.

## 3. Physical matrix and numerical gates

For each candidate, capture OS/kernel, CPU, GPU model, PCI IDs, physical
GPU topology, AMD SMI/ROCm architecture, HBM/VRAM, visibility, peer access,
native atomics, XGMI and ECC. Use no HSA architecture spoof for baseline
qualification; test explicit compatible overrides separately. The gfx1030
build is not a CDNA build. Use a separately qualified gfx90a build on
MI250 to verify architecture isolation/fallback. Do not advertise untested
hardware or optional collectives as supported.

On each appropriate matching installed runtime, follow the commands and
conditions in R2O_CI.md. Use a unique report directory for every run and
the exact reviewed revision. Mandatory for advertised gfx1030 profiles:
runtime-policy; gfx1030-core (at least two devices); gfx1030-alu;
gfx1030-triton; architecture-model. Run core-only and companion paths,
including absent/incompatible ALU, unsupported attention inputs and
fallback. Native GPTQ graph mode stays off unless separately qualified.
Test allocator lifetime, eager and graph replay, numerical comparisons
against independent references, invalid tensors, concurrency and cleanup.
Include W6800X/W6800X Duo and V620 if advertised; report untested cards.

For optional gfx1030 QR, qualify actual TP2 and TP4 peer/atomic groups
separately, use the approved rebuilt native module with ABI 1 and SHA-256,
and produce quickreduce-abi.json using qr-audit before running gfx1030-qr
against RCCL and FP64 reference with missing-module fallback. FP16 only, eager; graph collectives use RCCL. Do not enable
legacy custom AR by default. Test CDNA QR only on independently qualified
gfx942/gfx950 TP2 hardware if claiming support. On MI250 (gfx90a), run the
architecture-model and applicable runtime-policy profiles and demonstrate
gfx1030 optimizations and QR routes are not selected; actual multi-GPU
model generation/collectives use the supported RCCL fallback. Do not run
gfx1030-specific native kernels on MI250 or spoof its architecture.

Use reviewed local model snapshots with exact revision/config/tokenizer/
safetensors hashes, including the small model required by R2O_CI.md.
Run deterministic model output checks, not just successful server startup.
Record all per-suite counts and explicitly justified expected skips.

## 4. Serving and performance

Compare stock upstream at the same base, historical R2O baseline where
safely reproducible, and the candidate. Use identical hardware, GPU masks,
model/checkpoint, dtype, TP, attention backend as appropriate, context,
batch/concurrency, prompt/output lengths, MTP and warmup methodology.
Record TTFT, prefill tokens/s, decode tokens/s, end-to-end throughput,
p50/p95 latency, VRAM, errors and repetitions; include both short and
long-context cases (up to the qualified context limit). Use a local
Qwen3.8-27B checkpoint if available and independently verified; retain
its manifest privately. Report actual model and quantization, no
fabricated numerical targets. For tuned gfx1030 compare W6800X TP4
historical 51.5 tok/s MTP2 under matching conditions only; use the
documented six compute presets, preserve explicit overrides and compare
each applicable optimization independently. Capture native kernel
engagement and fallback proof, not merely flags or log labels.

Use the managed serving script from a dedicated unprivileged account.
Verify localhost default, explicit remote opt-in with appropriate TLS
and authentication, unauthorized/authorized requests, model/tool calling,
reasoning parsers, graceful stop, restart, status/log isolation and no
unowned process kill. Exercise failure/cleanup and concurrency safely;
do not expose a production service or test with real sensitive prompts.
Run only reviewed test models and approved artifacts.

## 5. Return a sanitized qualification report

For every test record revision/tree, environment and profile, exact
commands (redact private locations/secrets), expected and actual outcomes,
counts, failure details without credentials, and evidence hashes.
Summarize matrix by hardware, TP, precision, backend and feature as
PASS / FAIL / NOT RUN. Include CPU hosted run ID/artifact digest, port
manifest, lock digest, wheel audit, native/companion/module hashes,
license/SBOM/secret review verdict, owner settings checklist, and
performance baseline comparison. Attach sanitized reports or provide
them privately to the maintainer. No physical GPU pass or binary release
claim is established until this evidence is reviewed.

Only after the owner accepts all required gates may a new signed candidate
tag and release manifest be prepared per R2O_RELEASE_INTEGRITY.md.
