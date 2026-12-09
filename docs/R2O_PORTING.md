# R2O source reproduction — Correction 12

## Canonical source and scope

Current R2O is a full vLLM source tree, not the historical 0.11.0 patch
series. The reviewed base is upstream vllm-project/vllm commit
62d4bc3c7e33b1b6c906e233e6af2d3506c482ca, tree
b7622e5f8a0560d6eb8ce72536b2fdf0c2614993. GitHub's compare API confirms
this is an ancestor of the CPU-qualified 782b919170d24c49c227b17cf716f11296a50789
(140 commits ahead, zero behind). Complete recursive tree comparison at
that revision found 270 changed leaves: 178 additions, 76 modifications,
16 deletions; 9108 upstream and 9270 downstream leaves. The historical
patch files are preserved but must not be applied to current vLLM.

Export from a trusted full Git checkout with all base and target objects
present, using Python 3.12+ and Git on Linux. No dependency installation,
network fetch, model/GPU initialization or execution of target source is
performed by the port tool. Export rejects shallow source repositories;
use a full, non-partial clone and fetch the exact reviewed objects beforehand.
The local base-only transfer into a disposable bare verification repository
is not a network fetch and does not require the base's parent history. Use a disposable trusted repository,
not an untrusted repository with malicious local config. The tool writes
Git objects but never replaces the real index, checks out a branch,
changes a ref or runs hooks. It ignores uncommitted working-tree changes.

## Export and verify

```bash
REV=$(git rev-parse HEAD)
python3 -I -B tools/r2o_port.py --repo "$PWD" export \
  --revision "$REV" --output "/tmp/r2o-port-$REV"
```

The output directory must not already exist. It contains r2o.patch, a
full-index binary Git diff, and manifest.json with source commit, base
commit, both tree IDs and patch SHA-256. The tool checks that the base
is an ancestor, initializes a fresh bare Git object store, transfers only
the pinned base snapshot through the local file transport, checks that no
alternate object store or target commit/tree is available, and applies the
patch in a fresh temporary index. It refuses success unless git write-tree
reproduces the exact target tree, including all file modes, additions,
deletions and symlinks. The disposable object store is removed after the
round trip.
The patch is generated from committed objects and never from the working
tree. Do not publish the delta before license and secret review.

For independent verification in a separate trusted upstream Git clone
containing the pinned base commit, retain the trusted target tree and
patch digest independently of the received patch/manifest:

```bash
python3 -I -B /trusted/r2o/tools/r2o_port.py \
  --repo /trusted/upstream-vllm verify \
  --patch /trusted/port/r2o.patch \
  --tree "$REVIEWED_R2O_TREE" --sha256 "$REVIEWED_PATCH_SHA256"
```

A passing verification reconstructs tree content, not original commit
metadata, signatures, build outputs, or historical ancestry. Patch bytes
may differ across Git versions/configuration; the reconstructed tree is
the authoritative identity. The default base is the pinned upstream
ancestor. An explicit --base is for a separately reviewed port or test,
not permission to silently transplant to a different upstream version.

The dependency-light CI profile exercises real Git fixtures covering
binary files, executable mode changes, symlinks, additions/deletions,
uncommitted edits, corrupted digests, wrong target trees and wrong base
commits. Additional tests assert that target commit/tree and a newly added
binary blob are absent before applying the patch, verify that the temporary
store is removed, and reject shallow export sources. Run the full export and independent verification at the eventual
release candidate and retain the patch/manifest privately. Synthetic
fixtures and GitHub tree inventory checks do not substitute for that
full-checkout round trip. Source reproduction is separate from build
reproducibility and physical GPU qualification.

The hosted main-only gate also exports and reconstructs the exact committed
source tree using a full checkout as the exporter and a new base-only local
object store as the verifier. The manifest is printed in the job log; patch
bytes stay in the ephemeral runner. This proves the patch does not depend on
target Git objects, not that the base was independently acquired. The final
release candidate still requires an independently obtained upstream clone
and separately archived patch and manifest.


## Verified hosted Correction 12 record

Run 48403495879 (all steps passed, 245 tests, zero failures or skips)
reconstructed the base-only target tree for source revision
28ce43cde7c2174c0ec29fab8a9906baf8ac70c0:

- Tree: 72618cc4a88102c78575306f667ef75d281546b9
- Patch SHA-256: ac8cbab0506d21e40217d77b95d9e0f426902ff7cde910822e26997d822940fd
- Sanitized CPU artifact: 16333397429; GitHub-reported SHA-256:
  23aca02dd3d88b46c53968abbc1932d70e73e1d68c6666b9ac36dbb3c7d87da1

The job logs and artifact metadata were checked; the artifact bytes were
not independently downloaded. This closes the hosted source-level gate
for that revision, not the separate independent release-candidate clone
or physical/binary qualification. Repeat for the final reviewed candidate.

## Maintainer handoff — independent full-clone verification

Perform this once against the reviewed candidate on an authorized Linux host
(using an unprivileged account). Repeat on the final release
candidate if the source revision changes. No GPUs, package installation,
service changes, production checkout changes or credential disclosure are
needed. Use a private directory with sufficient disk space for two full
clones. Do not publish the patch or raw output before Correction 13.

1. From the owner's trusted review/hosted run, obtain the exact reviewed
   R2O commit and target tree, plus the base commit/tree listed above.
   Independently retain the CI manifest, patch digest and run ID. Do not
   accept HEAD, an arbitrary branch name or an untrusted bundle manifest as
   the expected identity.
2. Use the existing authorized GitHub CLI access to clone the private fork
   and separately clone the official upstream repository, without shallow,
   partial or shared/alternate object options.
3. Check source integrity and export. The variables below are intentionally
   required inputs; populate them from the trusted review before running.
   Use a trusted Git and CPython 3.12+ on the isolated host.

```bash
set -euo pipefail
umask 077
: "${REVIEWED_R2O_COMMIT:?Set the reviewed full commit SHA}"
: "${REVIEWED_R2O_TREE:?Set the reviewed full tree SHA}"
BASE=62d4bc3c7e33b1b6c906e233e6af2d3506c482ca
BASE_TREE=b7622e5f8a0560d6eb8ce72536b2fdf0c2614993
ROOT=$(mktemp -d /tmp/r2o-port-review.XXXXXXXX)
gh repo clone FaisalBiyari/vLLM-R2O "$ROOT/r2o" -- --no-checkout
git clone --no-checkout https://github.com/vllm-project/vllm.git "$ROOT/upstream"
git -C "$ROOT/r2o" checkout --detach "$REVIEWED_R2O_COMMIT"
test "$(git -C "$ROOT/r2o" rev-parse HEAD)" = "$REVIEWED_R2O_COMMIT"
test "$(git -C "$ROOT/r2o" rev-parse 'HEAD^{tree}')" = "$REVIEWED_R2O_TREE"
test -z "$(git -C "$ROOT/r2o" status --porcelain)"
for repo in "$ROOT/r2o" "$ROOT/upstream"; do
    test "$(git -C "$repo" rev-parse --is-shallow-repository)" = false
    test ! -e "$repo/.git/objects/info/alternates"
    if git -C "$repo" config --get-regexp '^(extensions\.partialclone|remote\..*\.promisor)$'; then
        echo "Partial/promisor clone is not acceptable" >&2
        exit 1
    fi
    git -C "$repo" fsck --full --no-reflogs
    test "$(git -C "$repo" rev-parse "$BASE^{tree}")" = "$BASE_TREE"
done
git -C "$ROOT/r2o" merge-base --is-ancestor "$BASE" "$REVIEWED_R2O_COMMIT"
if git -C "$ROOT/upstream" cat-file -e "$REVIEWED_R2O_COMMIT^{commit}" 2>/dev/null; then
    echo "Upstream verifier already contains the target commit" >&2
    exit 1
fi
if git -C "$ROOT/upstream" cat-file -e "$REVIEWED_R2O_TREE^{tree}" 2>/dev/null; then
    echo "Upstream verifier already contains the target tree" >&2
    exit 1
fi
python3 -I -B "$ROOT/r2o/tools/r2o_port.py" --repo "$ROOT/r2o" export \
    --revision "$REVIEWED_R2O_COMMIT" --output "$ROOT/export"
sha256sum "$ROOT/export/r2o.patch"
```

4. Record the digest of the trusted local export independently of the
   transported manifest (and compare with the hosted digest). A different
   Git version/configuration can legitimately produce different patch
   bytes; investigate and document any difference, never waive the expected
   target tree or accept a digest mismatch against the agreed local export.
   Set APPROVED_PATCH_SHA256 to the independently recorded/approved digest,
   not a hash computed from a subsequently received untrusted patch.
   Execute the independent verification against the official upstream clone:

```bash
: "${APPROVED_PATCH_SHA256:?Set the independently recorded export digest}"
python3 -I -B "$ROOT/r2o/tools/r2o_port.py" --repo "$ROOT/upstream" verify \
    --patch "$ROOT/export/r2o.patch" --tree "$REVIEWED_R2O_TREE" \
    --sha256 "$APPROVED_PATCH_SHA256"
test "$(git -C "$ROOT/r2o" rev-parse HEAD)" = "$REVIEWED_R2O_COMMIT"
test -z "$(git -C "$ROOT/r2o" status --porcelain)"
```

5. Return a private Markdown report named R2O_Correction_12_Independent_Verification.md.
   Include Git/Python versions; reviewed revision/tree and base revision/tree;
   clone source identities and no-shallow/no-alternates/no-promisor verdict;
   fsck verdict for each clone; target-object absence before verification;
   local and hosted patch SHA-256 and explanation of any difference; exact
   reconstructed tree and PASS/FAIL/NOT RUN; hosted run ID and evidence
   digest; and confirmation that the original source checkout was not changed
   by export. Retain patch/manifest and the trusted digest record privately.
   Redact private paths, remote credentials and sensitive log output. Do not
   alter upstream refs, push anything, move tags or release artifacts.
   Preserve failure evidence and stop on a failed gate. This report is source
   qualification only, not GPU, wheel or release approval.
