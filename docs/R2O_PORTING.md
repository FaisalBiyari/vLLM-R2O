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
performed by the port tool. Do not use a shallow or partial clone; fetch
the exact reviewed objects beforehand. Use a disposable trusted repository,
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
is an ancestor, applies the patch against the base in a fresh temporary
index, and refuses success unless git write-tree reproduces the exact
target tree, including all file modes, additions, deletions and symlinks.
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
commits. Run the full export and independent verification at the eventual
release candidate and retain the patch/manifest privately. Synthetic
fixtures and GitHub tree inventory checks do not substitute for that
full-checkout round trip. Source reproduction is separate from build
reproducibility and physical GPU qualification.

The hosted main-only gate also exports and reconstructs the exact committed
source tree using a full checkout. The manifest is printed in the job log;
patch bytes stay in the ephemeral runner. The independently archived release
candidate port still requires a separate verification in a trusted base clone.
