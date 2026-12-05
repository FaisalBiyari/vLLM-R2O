#!/usr/bin/env bash
# =============================================================================
# R2O 0.11.0 — build the self-sufficient RDNA2 serving image.
#
# Usage (from the docker/ folder of the R2O tree):   bash build.sh [tag]
# Default tag:                   r2o-gfx1030:0.11.0
#
# Env:
#   ALU_TREE    path to an ALU Attention 0.7.1 source tree (REQUIRED)
#   R2O_TREE    path to the R2O vLLM tree (default: this tree, i.e. ../)
#   MAX_JOBS    parallel build jobs (default 16)
#   DOCKER_NET  set to "host" on hosts whose docker default bridge has no DNS
#   BASE_IMAGE  override the ROCm base image
#   EXTRA_FORBID_PATTERNS  optional comma-separated regexes the publish-clean
#              gate also applies (e.g. a lab's storage-root pattern). Kept out
#              of this file so the committed tree stays publish-clean.
#
# Context layout (assembled in a temp dir, removed on exit):
#   Dockerfile, entrypoint.sh, LICENSE, README.md, quickreduce_build.sh
#   vllm/   = the R2O vLLM tree
#   alu/    = the ALU Attention tree (built IN the image -> publish-clean wheel)
# =============================================================================
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

TAG="${1:-r2o-gfx1030:0.11.0}"
R2O_TREE="${R2O_TREE:-$(cd .. && pwd)}"
ALU_TREE="${ALU_TREE:?set ALU_TREE=/path/to/ALU-Attention-0.7.1}"
MAX_JOBS="${MAX_JOBS:-16}"
DOCKER_NET="${DOCKER_NET:-}"
BASE_IMAGE="${BASE_IMAGE:-rocm/dev-ubuntu-26.04:10.1.0-full}"
EXTRA_FORBID_PATTERNS="${EXTRA_FORBID_PATTERNS:-}"

[ -d "$R2O_TREE" ] || { echo "ERROR: R2O tree not found: $R2O_TREE" >&2; exit 2; }
[ -d "$ALU_TREE" ] || { echo "ERROR: ALU tree not found: $ALU_TREE" >&2; exit 2; }

# pinned provenance (baked into image LABELs); env overrides win (e.g. when
# running as a different user, where git's safe.directory may refuse the repo)
R2O_COMMIT="${R2O_COMMIT:-$(git -C "$R2O_TREE" rev-parse HEAD 2>/dev/null || echo unknown)}"
# Real build date for the provenance label (overridable from the env).
BUILD_DATE="${BUILD_DATE:-$(date -u +%Y-%m-%dT%H:%M:%SZ)}"
ALU_COMMIT="${ALU_COMMIT:-$(git -C "$ALU_TREE" rev-parse HEAD 2>/dev/null || echo unknown)}"
echo "R2O tree : $R2O_TREE @ $R2O_COMMIT"
echo "ALU tree : $ALU_TREE @ $ALU_COMMIT"

CTX=$(mktemp -d)
trap 'rm -rf "$CTX"' EXIT
mkdir -p "$CTX/vllm" "$CTX/alu"
# real copies (~200 MB): portable across filesystems; the context is temporary
# and removed on exit
cp -a "$R2O_TREE/." "$CTX/vllm/"
cp -a "$ALU_TREE/." "$CTX/alu/"
rm -rf "$CTX/vllm/.git" "$CTX/alu/.git"   # not part of the build context
cp Dockerfile entrypoint.sh quickreduce_build.sh "$CTX/"
cp "$R2O_TREE/LICENSE" "$CTX/LICENSE"
cp "$R2O_TREE/README.md" "$CTX/README.md"

# lab-specific publish-clean patterns -> file in the temp context (build-time
# only, never committed). EXTRA_FORBID_PATTERNS is comma-separated (systemd-safe
# single-line value); split it to one pattern per line so the gate (which reads
# lines) compiles each independently. Written to a file (not ARG/env) so a
# regex full of [ ] ( ) survives verbatim into the image.
if [ -n "$EXTRA_FORBID_PATTERNS" ]; then
  # comma -> newline (each entry is one regex, itself comma-free)
  printf '%s' "$EXTRA_FORBID_PATTERNS" | tr ',' '\n' | sed '/^$/d' > "$CTX/forbid-extras.txt"
  echo "publish-clean lab extras: $(wc -l < "$CTX/forbid-extras.txt") pattern(s) from env (not committed)"
  cat "$CTX/forbid-extras.txt"
else
  : > "$CTX/forbid-extras.txt"
  echo "publish-clean: no lab extras (generic gate only)"
fi

echo "build context: $CTX ($(du -sh "$CTX" 2>/dev/null | cut -f1))"

docker build \
  ${DOCKER_NET:+--network=$DOCKER_NET} \
  --build-arg BASE_IMAGE="$BASE_IMAGE" \
  --build-arg R2O_TREE_COMMIT="$R2O_COMMIT" \
  --build-arg ALU_TREE_COMMIT="$ALU_COMMIT" \
  --build-arg BUILD_DATE="$BUILD_DATE" \
  --build-arg MAX_JOBS="$MAX_JOBS" \
  -t "$TAG" \
  -f "$CTX/Dockerfile" "$CTX"

echo
echo "=== image ==="
docker images "$TAG"
echo
echo "BUILD DONE: $TAG"
