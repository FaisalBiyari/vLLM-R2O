# R2O candidate release integrity — Correction 14

## Version and release boundaries

The upstream base is 0.34.1.dev0 at
62d4bc3c7e33b1b6c906e233e6af2d3506c482ca. R2O's own candidate is
0.12.1-rc.1. The verified gfx1030 ROCm 10.1 installer now uses
tools/r2o_release.py to stamp
0.34.1.dev0+r2o.0.12.1.rc1.rocm101.g<12-hex-commit>
via the existing setup.py VLLM_VERSION_OVERRIDE mechanism. The upstream
public version component and the package name vllm are retained; the
local suffix distinguishes an independently maintained candidate wheel
and its source. A separate CDNA build requires its own reviewed profile.
Do not upload this distribution to upstream's package index or imply
upstream endorsement.

Historical v0.12.0 tag and draft assets predate the corrections. They
are not qualified for current main. Keep them unpublished and unchanged.
Do not retag v0.12.0 or replace its assets in place. The new candidate tag
v0.12.1-rc.1 is proposed, not created by these changes. Select the immutable
candidate only after the approved dependency lock and all source fixes
are committed, then build and test that exact revision. If a gate fails,
correct the source and choose a new candidate identity. Never move a
published tag to make an old artifact appear current.

## Build and artifact audit

Use the approved wheel manifest, trusted toolchain and verified installer.
The install report includes source-commit.txt, source-tree.txt,
dependency-lock.json and SHA-256, build-toolchain.txt, build log, installed
package versions and origin/dependency checks, native symbols, wheel(s)
and SHA256SUMS.txt. wheel-audit.json binds the actual clean checkout and
approved lock bytes; native-abi.json binds the imported module bytes to
the same wheel/lock/revision/tree and records ABI/interface results.

The audit requires a Linux x86_64 wheel targeting CPython 3.12 (or a
compatible abi3 tag), exact dist-info and filename/METADATA identity,
WHEEL 1.0 with matching tags and non-purelib status, license declarations,
a native ELF64 x86_64 shared-object header, byte-identical required notices
and exact RECORD file inventory, sizes and SHA-256 contents. Missing or unsafe
members, stale versions and inconsistent hashes fail before installation.
Pip consumes only the audited hash. Installed metadata and imported
vLLM version must match the expected candidate. Existing GPTQ graph ABI 2,
ALU decode ABI 3 / integration ABI 1, symbols and dependency gates remain.
The separate qr-audit command checks an independently approved external
QuickReduce binary digest, imported module identity, complete ABI 1 APIs,
profile gfx1030-fp16-fp-v1 and 327680-byte capacity. QR stays default-off;
its interface pass is not peer/group or numerical qualification.
RECORD and a local provenance record establish consistency, not publisher
authentication, build correctness, bit-for-bit reproducibility or GPU
qualification. Native dependencies and their licenses remain subject to
the final binary audit.

## Exact signed asset inventory

tools/r2o_release.py manifest-create inventories an explicit flat approved
asset set, requiring the candidate wheel, approved lock, wheel audit and
native ABI report with matching revision/tree/lock/version/wheel hash.
Additional dependency wheels must be in the approved lock; ALU needs the
matching companion ABI evidence; a standalone QR .so needs matching
quickreduce-abi.json. Unknown standalone .so assets, stale vLLM wheels,
symlinks, missing/extra files and mismatched evidence fail. manifest-verify
requires an independently approved manifest SHA-256 and source/tree/lock
identity and recomputes the exact inventory. Neither command signs,
publishes or validates the truth of qualification evidence. The owner
must independently approve the final asset set, sign the manifest and
immutable tag with the existing trusted signing identity, verify signature
fingerprints and peeled tag commit, and re-verify exact downloaded bytes.
Use [R2O_RELEASE_BUILD_HANDOFF.md](R2O_RELEASE_BUILD_HANDOFF.md) for the
commands and acceptance scope.

## Required release evidence and publication approval

- Exact source commit/tree, reviewed upstream base, full-tree port export
  and independent reconstruction, and successful hosted CI artifact.
- Independently reviewed complete dependency lock and artifact digests,
  toolchain/OS and build evidence; separately approved ALU/QR inputs.
- Fresh clean-room install and dependency closure; wheel audit and
  native symbol/ABI evidence; applicable numerical, graph, collective,
  serving and performance results on each supported device family.
- Whole-history secret scan, license inventory/SBOM, privacy review of
  all candidate and historical assets, and confirmed owner/repository
  security settings, per [the public-release audit](R2O_PUBLIC_RELEASE_AUDIT.md).
- Maintainer-reviewed manifest listing every final asset's SHA-256 and
  source revision. Verify manifest against exact downloaded bytes.
  Sign the reviewed candidate tag and manifest using the owner's existing
  trusted signing workflow. No new signing credentials belong in the repo.
- Compare independently built wheels; investigate differences and
  record toolchain/build details. Do not claim reproducible binary builds
  without matching outputs. Exclude raw private logs and secrets from
  released evidence. Do not publish until every required gate is satisfied.

See R2O_FINAL_QUALIFICATION.md for the execution checklist. A CPU green
check is necessary, not sufficient. The installer deliberately fails
closed when no approved wheel lock exists.
