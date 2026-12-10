# Correction 14 — maintainer release build and signing handoff

Mandatory qualification procedure, not an approved release. Run as an
unprivileged operator on isolated Linux x86_64 CPython 3.12, with reviewed
tools, disk/RAM and independently approved inputs. Never modify production
venvs/services, kernel or PCI isolation, old releases, refs or credentials
to pass a gate. Keep raw evidence private. Select the immutable candidate
only after all source fixes and the approved lock are committed.

## 1. Source and dependency acquisition

Obtain the reviewed full commit/tree independently of the candidate
bundle. Follow R2O_PORTING.md for the authenticated full clone and
independent base reconstruction. Set SRC to the absolute clean checkout,
PREP_PY to trusted CPython 3.12 with reviewed packaging installed, and
REVIEWED_R2O_COMMIT / REVIEWED_R2O_TREE to approved full identities.

```bash
set -euo pipefail
umask 077
test "$(git -C "$SRC" rev-parse HEAD)" = "$REVIEWED_R2O_COMMIT"
test "$(git -C "$SRC" rev-parse 'HEAD^{tree}')" = "$REVIEWED_R2O_TREE"
test -z "$(git -C "$SRC" status --porcelain)"
"$PREP_PY" -I -c 'import sys,platform,packaging; assert sys.implementation.name == "cpython" and sys.version_info[:2] == (3,12) and sys.platform == "linux" and platform.machine() == "x86_64"; print(sys.version, packaging.__version__)'
AUDIT=$(mktemp -d /tmp/r2o-build-review.XXXXXXXX)
mkdir "$AUDIT/wheels" "$AUDIT/empty-wheels"
WHEELHOUSE="$AUDIT/wheels"
LOCK="$AUDIT/r2o-install-lock.json"
```

Acquire one exact target-compatible wheel per distribution using
independently reviewed AMD/TheRock, AMD Triton and PyPI publisher
sources. Do not mix untrusted indexes or accept same-named wheels from
another publisher. Acquire the vendor pins separately and resolve the
remaining closure against reviewed candidate wheels, preferably offline,
in an isolated preparation environment. Required pins:

| Distribution | Version |
| --- | --- |
| rocm | 10.1.0 |
| torch | 2.13.0+rocm10.1.0 |
| torchvision | 0.28.0+rocm10.1.0 |
| torchaudio | 2.11.0+rocm10.1.0 |
| triton | 3.8.0+git669b31ac.rocm10.0.0 |
| wheel | 0.48.0 |
| pybind11 | 3.0.4 |

Include the complete exact ROCm SDK core/libraries/devel/device-gfx1030,
matching amd-torch-device-gfx1030 and amd-torchvision-device-gfx1030,
a separately reviewed exact rocm-bootstrap wheel, and the build/runtime
and requested-extras closure from requirements/rocm.txt,
requirements/common.txt and tools/r2o_check_environment.py. For each
artifact record version, approved origin/URL or build origin, supplier
evidence, size, SHA-256, METADATA requirements/extras, tags, license/SBOM
and review disposition. Do not execute candidate packages to inspect
metadata. If a required wheel is unavailable or incompatible, report the
blocker; never silently substitute a version or manufacture a hash.

TheRock's rocm selector may be distributed as an sdist. Follow
R2O_INSTALLATION_SECURITY.md to authenticate and inspect the exact
sdist, then build its selector wheel in a disposable network-restricted
preparation environment with approved build inputs and
ROCM_SDK_TARGET_FAMILY=gfx1030. Record source digest, toolchain, target,
generated wheel and hash. No sdist is accepted by the end-user installer.

### Hosted publisher inventory (Phase 19)

The read-only [dependency inventory workflow](../.github/workflows/r2o-dependency-inventory.yml)
observes the fixed historical pins on separate official AMD core/framework
and PyPI indexes, including the core/libraries/devel/gfx1030 SDK packages.
The inventory-only mode downloads no package. The optional bounded
artifact probe downloads unambiguous candidates privately, checks the
publisher digest when available, computes observed SHA-256, validates
wheel identity/WHEEL/RECORD and reads dependency metadata without
installing, importing or executing any package. The selector tarball
is inspected as inert data; its source and build-file digests are
recorded, not a built wheel. The probe has explicit per-artifact and
total byte caps; oversized or unavailable packages remain unresolved.
Observed digests from HTTPS without publisher hashes are not independent
supplier authorization. No probe result can approve the lock. The
report records exact matching CPython 3.12 Linux x86_64 candidates,
index-provided hashes when present and index-document digests. Network or
metadata rejection is distinct from an absent exact pin. A selector sdist
is explicitly not an installation wheel. It does not resolve transitive
dependencies, verify a complete wheelhouse, attest publisher identity or approve any
substitution. The output is NOT_APPROVED and must not be renamed as the
release lock. Review actual artifact bytes and complete the steps below.
The supplemental report covers the two exact device extras found in real
metadata, explicit bootstrap versions and compiler/audio comparators. It is
also unapproved. See [prequalification research](R2O_PREQUALIFICATION_RESEARCH.md)
for the confirmed dependency conflict and required comparative qualification.

## 2. Lock preparation and artifact-only validation

Generate the candidate manifest from the reviewed wheelhouse. This
inventories bytes, not supplier trust. If approved exact HTTPS URLs are
available, add --urls /trusted/wheel-urls.json to the create command.
If actual torch METADATA conflicts with the pinned Triton, use
--torch-triton-exception /trusted/exception.json only with an independently
reviewed JSON object containing the exact requirement and reason.
No automatic waiver, metadata editing or ignored dependency error.

```bash
"$PREP_PY" -I -B "$SRC/tools/r2o_install_lock.py" create "$WHEELHOUSE" "$LOCK"
sha256sum "$LOCK"
```

Obtain APPROVED_LOCK_SHA256 independently from the maintainer's actual
review of the manifest and its artifact origins. Validate all archive
bytes, internal tags, RECORD, Requires-Python, recursive dependencies and
requested extras without installing or importing any candidate package:

```bash
"$PREP_PY" -I -B "$SRC/tools/r2o_check_environment.py" "$LOCK" "$SRC" \
  --wheelhouse "$WHEELHOUSE" --lock-sha256 "$APPROVED_LOCK_SHA256"
"$SRC/install-r2o.sh" --check-only --python "$PREP_PY" \
  --venv "$AUDIT/preflight-venv" --lock "$LOCK" \
  --lock-sha256 "$APPROVED_LOCK_SHA256" --wheelhouse "$WHEELHOUSE" --skip-alu
```

Pip additionally checks actual host glibc compatibility. Neither
WHEELHOUSE_CLOSURE_PASS nor ARTIFACT_CHECK_COMPLETE is a native/GPU
pass. Strict format/RECORD checks may expose nonconforming supplier
wheels: stop, retain evidence and obtain reviewed replacement bytes or
a separately reviewed compatibility fix. No unapproved bypass.

After review and initial isolated install checks, submit the actual lock
for owner-approved commit as requirements/r2o-install-lock.json.
No credentials, internal endpoints, private paths, wheels or raw logs
belong in the commit. For the ordinary download-only one-command
experience, all missing wheels must have independently approved exact
HTTPS URLs. Test the committed default lock using --check-only and
--wheelhouse "$AUDIT/empty-wheels" on a clean checkout. If any artifact is
local-only, document how to provide its approved bundle (default
requirements/wheels or --wheelhouse). Re-pin source/tree after the lock
commit and repeat candidate qualification on that revision.

## 3. Core clean-room build and native ABI evidence

Use fresh venvs; after acquisition deny network egress in the isolated
build environment, not on a production host. Record exact OS, Python
patch, compiler, SDK, linker and build-tool origins/versions. Run:

```bash
"$SRC/install-r2o.sh" --python "$PREP_PY" --venv "$AUDIT/core-venv" \
  --lock "$LOCK" --lock-sha256 "$APPROVED_LOCK_SHA256" \
  --wheelhouse "$WHEELHOUSE" --skip-alu
test -f "$AUDIT/core-venv/r2o-install/INSTALL_COMPLETE"
(
  source "$AUDIT/core-venv/bin/activate"
  bash "$SRC/verify-r2o.sh" --core-only
)
```

For the immutable candidate, also test the committed-default installation
(no external lock/hash flags, in a fresh venv). Retain the private
r2o-install report: source commit/tree, lock and SHA-256, Python version,
build-toolchain.txt, build.log, installed-package inventory, before/after
dependency checks, wheel-audit.json, native-abi.json, native symbols,
fresh wheels, SHA256SUMS.txt and INSTALL_COMPLETE. Confirm PEP 610 origins
match approved wheel names/digests; both JSON reports bind the same source,
tree, lock and wheel; imported bytes equal audited archive members.
Inspect ELF architecture, linked/static dependencies and actual gfx1030
code-object targets with approved read-only tools; record compiler inputs
and binary/SBOM/license evidence per R2O_PUBLIC_RELEASE_AUDIT.md.
The ABI report proves imports and interface checks only.

Repeat the build independently in another fresh isolated environment
with identical inputs. Compare wheel SHA-256 and native/archive member
hashes; investigate differences using compiler/linker metadata. Preserve
both reports; do not claim bitwise binary reproducibility from source-tree
reconstruction or two successful imports.

## 4. Optional ALU companion

The historical 0.13.1 wheel is not qualification evidence. Reviewed
ALU source reference 616bafd8a9607a221dd8088f2767ef6e2ca9fd6c
declares version 0.14.0a1 and GPL-3.0-only for its combined distribution,
with inherited Apache-2.0 notices. This is a source reference, not a
verified compatible artifact or a mandate to use that revision. Select
an independently approved ALU source revision; review license/NOTICE,
corresponding-source obligations and integration/redistribution terms.
Keep ALU separate and optional unless all applicable license gates pass.

From a clean full ALU checkout of the approved revision, use its documented
source-only build procedure with the matching approved ROCm/Python/torch
stack. The reviewed source uses scripts/build_engine_wheel.py --output-dir.
Retain its native source identity, source SHA-256 inventory, wheel build
JSON, compiler inputs, license notices and actual rebuilt wheel hash.
Set APPROVED_ALU_WHEEL and APPROVED_ALU_SHA256 only after independent review.

```bash
"$SRC/install-r2o.sh" --check-only --python "$PREP_PY" \
  --venv "$AUDIT/alu-preflight" --lock "$LOCK" \
  --lock-sha256 "$APPROVED_LOCK_SHA256" --wheelhouse "$WHEELHOUSE" \
  --alu-wheel "$APPROVED_ALU_WHEEL" --alu-sha256 "$APPROVED_ALU_SHA256"
"$SRC/install-r2o.sh" --python "$PREP_PY" --venv "$AUDIT/full-venv" \
  --lock "$LOCK" --lock-sha256 "$APPROVED_LOCK_SHA256" \
  --wheelhouse "$WHEELHOUSE" \
  --alu-wheel "$APPROVED_ALU_WHEEL" --alu-sha256 "$APPROVED_ALU_SHA256"
(
  source "$AUDIT/full-venv/bin/activate"
  bash "$SRC/verify-r2o.sh"
)
```

Require actual companion distribution/imported version, wheel/module
hashes, decode ABI 3, integration ABI 1, fwd_varlen/dec and supported
capability intersection. Preserve separate core/full reports. Execute
the companion/fallback/numerical profiles in R2O_CI.md.

## 5. Optional QuickReduce and architecture isolation

QuickReduce remains default-off, outside the core wheel ABI pass.
If advertised/distributed, rebuild its canonical ABI 1 module from a
separate clean disposable checkout (QR_SRC) of the identical candidate,
with the approved installed ROCm stack. Do not build into production or
copy the experimental directory alone.

```bash
test "$(git -C "$QR_SRC" rev-parse HEAD)" = "$REVIEWED_R2O_COMMIT"
test "$(git -C "$QR_SRC" rev-parse 'HEAD^{tree}')" = "$REVIEWED_R2O_TREE"
test -z "$(git -C "$QR_SRC" status --porcelain)"
(
  source "$AUDIT/core-venv/bin/activate"
  VENV="$AUDIT/core-venv" bash "$QR_SRC/experimental/gfx1030/quickreduce/build.sh"
)
QR_SO="$QR_SRC/experimental/gfx1030/quickreduce/qr_gfx1030_vllm031.so"
sha256sum "$QR_SO"
```

Record build inputs, independently approved digest, ELF/code-object
targets and licenses. Set APPROVED_QR_SHA256 from the independent review.
The isolated interface verifier checks actual binary identity and all APIs:

```bash
(
  source "$AUDIT/core-venv/bin/activate"
  python -I -B "$SRC/tools/r2o_release.py" qr-audit --binary "$QR_SO" \
    --sha256 "$APPROVED_QR_SHA256" \
    --runtime-report "$AUDIT/core-venv/r2o-install/native-abi.json" \
    --output "$AUDIT/quickreduce-abi.json"
  VLLM_ROCM_GFX1030_QUICK_REDUCE=1 VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=FP \
    VLLM_ROCM_GFX1030_QUICK_REDUCE_SO="$QR_SO" bash "$SRC/verify-r2o.sh" --core-only
)
```

Require QR_ABI_PASS, integer ABI 1, profile gfx1030-fp16-fp-v1, exact
327680-byte capacity and all methods. On eligible visible gfx1030 devices,
confirm actual module admission rather than fallback. Run the physical
TP2/TP4 peer/atomic, numerical/collective and RCCL fallback checks in
R2O_QUICKREDUCE.md and R2O_CI.md. If any gate is missing, keep QR off and
do not advertise it. A separate reviewed CDNA build is required for
gfx90a isolation; never spoof MI250 to gfx1030 for baseline testing.

## 6. Exact release assets and owner signing

Only after Corrections 12–15 are accepted for the immutable candidate,
assemble an explicitly approved flat ASSETS directory. Include the
candidate wheel, r2o-install-lock.json, matching wheel-audit.json and
native-abi.json, reviewed sanitized SBOM and public evidence. Additional
dependency wheels must match the approved lock. If distributing ALU,
include only the exact separately licensed/qualified companion with
matching full-profile ABI report. Optional non-wheel artifacts need separately reviewed provenance, digest,
license and physical evidence. If distributing QR, include its exact
qr_gfx1030_vllm031.so and matching quickreduce-abi.json; other standalone
.so assets are rejected by this release profile. Do not include raw logs, private data or unreviewed assets.
The manifest utility validates byte/identity consistency, not authorization,
signatures, licenses or the truth of hardware evidence.

```bash
# CANDIDATE_WHEEL is the actual reviewed wheel basename.
# Explicitly list every approved basename; add reviewed extra assets as needed.
"$PREP_PY" -I -B "$SRC/tools/r2o_release.py" manifest-create \
  --assets "$ASSETS" --revision "$REVIEWED_R2O_COMMIT" \
  --tree "$REVIEWED_R2O_TREE" --lock-sha256 "$APPROVED_LOCK_SHA256" \
  --asset "$CANDIDATE_WHEEL" --asset r2o-install-lock.json \
  --asset wheel-audit.json --asset native-abi.json --asset source.cdx.json \
  --output "$AUDIT/release-manifest.json"
```

Before signing, run the additional private preflight after assembling
and independently reviewing the manifest and full evidence index. The
qualification handoff specifies the extra candidate-bound attestation
fields and benchmark artifact hashes. Obtain APPROVED_MANIFEST_SHA256
and APPROVED_INDEX_SHA256 from that independent review; use the actual
owner-approved scope options (example includes ALU):

~~~bash
"$PREP_PY" -I -B "$SRC/tools/r2o_release_preflight.py" \
  --source "$SRC" --assets "$ASSETS" \
  --revision "$REVIEWED_R2O_COMMIT" --tree "$REVIEWED_R2O_TREE" \
  --lock-sha256 "$APPROVED_LOCK_SHA256" \
  --manifest "$AUDIT/release-manifest.json" --manifest-sha256 "$APPROVED_MANIFEST_SHA256" \
  --index "$PRIVATE_INDEX" --index-sha256 "$APPROVED_INDEX_SHA256" \
  --evidence-dir "$PRIVATE_FLAT_EVIDENCE" --scope alu \
  --output "$AUDIT/private-release-preflight.json"
~~~

Require RELEASE_PREFLIGHT_CONSISTENCY_PASS; keep the resulting private
packet separate from public assets. Keep source, assets and private evidence
in disjoint directories; both the manifest and private index must be outside
all three. Never copy the private index into the asset directory.
It checks consistency, not the truth
of operator attestations or authority to publish. If any identity or
optional scope differs, stop and qualify the exact candidate bytes.

Keep manifest/signature outside the flat asset directory. Only the owner
may authorize signing, pushing a tag, uploading a release or changing
visibility. Verify the candidate tag is unused locally AND remotely
before signing; never move an existing tag. Use the owner's existing
trusted signing workflow; never generate/export a private key or handle
passphrases in a report. Example for an independently trusted exact
OpenPGP signing-key fingerprint OWNER_SIGNING_FPR and approved unused
CANDIDATE_TAG (local signing only):

```bash
if git -C "$SRC" rev-parse --verify "refs/tags/$CANDIDATE_TAG"; then
  echo "Candidate tag already exists" >&2
  exit 1
fi
git -C "$SRC" -c gpg.format=openpgp tag -s -u "$OWNER_SIGNING_FPR!" \
  -m "R2O reviewed candidate $CANDIDATE_TAG" "$CANDIDATE_TAG" "$REVIEWED_R2O_COMMIT"
test "$(git -C "$SRC" rev-parse "$CANDIDATE_TAG^{commit}")" = "$REVIEWED_R2O_COMMIT"
git -C "$SRC" -c gpg.format=openpgp verify-tag --raw "$CANDIDATE_TAG" \
  >"$AUDIT/tag-signature.status" 2>&1
awk -v f="$OWNER_SIGNING_FPR" '$1=="[GNUPG:]" && $2=="VALIDSIG" && $3==f {ok=1} END{exit !ok}' "$AUDIT/tag-signature.status"
gpg --local-user "$OWNER_SIGNING_FPR!" --armor --detach-sign \
  --output "$AUDIT/release-manifest.json.asc" "$AUDIT/release-manifest.json"
```

For an SSH signing workflow, use the approved pinned allowed-signers
policy and equivalent independently verified manifest signature. In a
separate verifier, obtain the trusted public keyring/fingerprint and
approved source/tree/lock identities independently of the release.
Use the actual downloaded assets, excluding manifest/signature from
ASSETS. Verify detached signature and exact signer before hashing manifest:

```bash
gpgv --keyring "$TRUSTED_OWNER_KEYRING" --status-fd 1 \
  "$AUDIT/release-manifest.json.asc" "$AUDIT/release-manifest.json" \
  >"$AUDIT/manifest-signature.status"
awk -v f="$OWNER_SIGNING_FPR" '$1=="[GNUPG:]" && $2=="VALIDSIG" && $3==f {ok=1} END{exit !ok}' "$AUDIT/manifest-signature.status"
MANIFEST_SHA=$(sha256sum "$AUDIT/release-manifest.json" | cut -d ' ' -f 1)
"$PREP_PY" -I -B "$SRC/tools/r2o_release.py" manifest-verify \
  --assets "$ASSETS" --manifest "$AUDIT/release-manifest.json" \
  --manifest-sha256 "$MANIFEST_SHA" --revision "$REVIEWED_R2O_COMMIT" \
  --tree "$REVIEWED_R2O_TREE" --lock-sha256 "$APPROVED_LOCK_SHA256"
```

Verify tag signature and peeled commit with the pinned signer on the
independent host too. An unsigned checksum downloaded with an untrusted
manifest is not independent authentication. No pushes, uploads or release
publication are authorized by this procedure. Historical assets stay
unchanged.

## 7. Return private evidence

Return R2O_Correction_14_Release_Build_Qualification.md with exact source
commit/tree, lock and supplier approval inventory; metadata closure,
artifact preflight, default install and both independent build results;
toolchain, version, native ABI, module hashes and code-object evidence;
ALU/QR source/build/interface status where applicable; binary license/SBOM
verdicts, build differences, exact release asset inventory and signature/tag
status when authorized. For each gate give PASS, FAIL or NOT RUN and
blockers. Keep raw logs, private paths and credentials out of the report.
Correction 15 physical qualification remains mandatory.
