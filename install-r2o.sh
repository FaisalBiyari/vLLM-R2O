#!/usr/bin/env bash
# R2O verified one-command installation (Linux x86_64 / Python 3.12 / gfx1030).
# See docs/R2O_INSTALLATION_SECURITY.md for the dependency bundle contract.
set -Eeuo pipefail
umask 077

REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
VENV="${VENV:-$REPO/r2o-venv}"
MAX_JOBS="${MAX_JOBS:-}"
LOCK="${R2O_INSTALL_LOCK:-}"
LOCK_SHA="${R2O_INSTALL_LOCK_SHA256:-}"
WHEELHOUSE="${R2O_WHEELHOUSE:-}"
PYTHON="${R2O_PYTHON:-}"
ALU_WHL="${ALU_WHEEL:-}"
ALU_SHA="${ALU_WHEEL_SHA256:-}"
SKIP_ALU=0
CHECK_ONLY=0
STAGE=""
WORKTREE=""
CREATED=0

log() { printf '\n=== %s\n' "$*"; }
die() { printf '\n!!! FATAL: %s\n' "$*" >&2; exit 1; }
usage() {
  cat <<'USAGE'
Usage: ./install-r2o.sh [--venv DIR] [--python PATH] [--max-jobs N]
       [--lock FILE --lock-sha256 HEX] [--wheelhouse DIR]
       [--alu-wheel PATH|HTTPS_URL --alu-sha256 HEX | --skip-alu]
       [--check-only]

The installer uses a committed dependency lock, or an explicitly trusted
external lock and SHA-256. Each wheel must be locally available or have an
exact HTTPS URL in that lock. No live package-index resolution is performed.
An existing trusted Python 3.12 interpreter (system or managed) is required.
--check-only stages and verifies artifacts without installing or building;
it also accepts a trusted newer CPython for artifact validation only.
USAGE
}
need_value() { [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || die "$1 requires a value"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --help|-h) usage; exit 0 ;;
    --venv) need_value "$@"; VENV="$2"; shift 2 ;;
    --python) need_value "$@"; PYTHON="$2"; shift 2 ;;
    --max-jobs) need_value "$@"; MAX_JOBS="$2"; shift 2 ;;
    --lock) need_value "$@"; LOCK="$2"; shift 2 ;;
    --lock-sha256) need_value "$@"; LOCK_SHA="$2"; shift 2 ;;
    --wheelhouse) need_value "$@"; WHEELHOUSE="$2"; shift 2 ;;
    --alu-wheel) need_value "$@"; ALU_WHL="$2"; shift 2 ;;
    --alu-sha256) need_value "$@"; ALU_SHA="$2"; shift 2 ;;
    --skip-alu) SKIP_ALU=1; shift ;;
    --check-only) CHECK_ONLY=1; shift ;;
    *) die "unknown argument: $1" ;;
  esac
done

[[ "$(uname -s)-$(uname -m)" == Linux-x86_64 ]] || die "Linux x86_64 required"
[[ $CHECK_ONLY == 1 || $EUID != 0 ]] || die "run as an unprivileged user, not root"
if [[ -z "$MAX_JOBS" ]]; then
  CORES=$(nproc)
  MAX_JOBS=$(( CORES > 16 ? 16 : CORES > 2 ? CORES - 2 : 1 ))
fi
[[ "$MAX_JOBS" =~ ^[1-9][0-9]{0,2}$ ]] && (( MAX_JOBS <= 256 )) ||
  die "max-jobs must be an integer in 1..256"
if [[ $SKIP_ALU == 1 && ( -n "$ALU_WHL" || -n "$ALU_SHA" ) ]]; then
  die "--skip-alu conflicts with companion wheel options"
fi
if [[ -n "$ALU_WHL" || -n "$ALU_SHA" ]]; then
  [[ -n "$ALU_WHL" && "$ALU_SHA" =~ ^[0-9a-f]{64}$ ]] ||
    die "--alu-wheel requires an independently trusted --alu-sha256"
  if [[ "$ALU_WHL" != *://* ]]; then
    [[ -f "$ALU_WHL" && ! -L "$ALU_WHL" ]] || die "companion must be a regular wheel"
    ALU_WHL=$(realpath -e -- "$ALU_WHL")
  fi
fi
if [[ -n "$LOCK" ]]; then
  [[ "$LOCK_SHA" =~ ^[0-9a-f]{64}$ ]] ||
    die "--lock requires an independently trusted --lock-sha256"
  [[ -f "$LOCK" && ! -L "$LOCK" ]] || die "lock must be a regular file"
  LOCK="$(realpath -e -- "$LOCK")" || die "lock does not exist"
else
  [[ -z "$LOCK_SHA" ]] || die "--lock-sha256 requires --lock"
fi

for tool in git realpath mktemp sha256sum curl nm; do
  command -v "$tool" >/dev/null || die "required host tool missing: $tool"
done
if [[ -z "$PYTHON" ]]; then
  PYTHON=$(command -v python3.12 || true)
  if [[ -z "$PYTHON" ]] && command -v uv >/dev/null; then
    PYTHON=$(UV_NO_CONFIG=1 UV_OFFLINE=1 UV_PYTHON_DOWNLOADS=never uv python find 3.12 2>/dev/null || true)
  fi
  if [[ -z "$PYTHON" && $CHECK_ONLY == 1 ]]; then
    PYTHON=$(command -v python3 || true)
  fi
fi
[[ -n "$PYTHON" ]] || die "install trusted Python 3.12 first or supply --python"
PYTHON=$(command -v -- "$PYTHON") || die "Python executable not found"
PYTHON=$(realpath -e -- "$PYTHON") || die "Python executable not found"
if [[ $CHECK_ONLY == 1 ]]; then
  "$PYTHON" -I -c 'import sys; sys.exit(not (sys.implementation.name == "cpython" and sys.version_info[:2] >= (3, 12)))' ||
    die "artifact preflight requires CPython 3.12 or newer"
else
  "$PYTHON" -I -c 'import sys; sys.exit(not (sys.implementation.name == "cpython" and sys.version_info[:2] == (3, 12)))' ||
    die "installation requires CPython 3.12"
fi

COMMIT=$(git -C "$REPO" rev-parse --verify HEAD) || die "a Git source checkout is required"
[[ -z "$(git -C "$REPO" status --porcelain --untracked-files=no)" ]] ||
  die "tracked source is dirty; commit or restore changes before installing"
if [[ -z "$LOCK" ]]; then
  DEFAULT_LOCK="requirements/r2o-install-lock.json"
  git -C "$REPO" cat-file -e "$COMMIT:$DEFAULT_LOCK" 2>/dev/null ||
    die "no approved dependency lock is shipped yet; see docs/R2O_INSTALLATION_SECURITY.md"
  WHEELHOUSE="${WHEELHOUSE:-$REPO/requirements/wheels}"
else
  WHEELHOUSE="${WHEELHOUSE:-$(dirname -- "$LOCK")/wheels}"
fi
WHEELHOUSE=$(realpath -m -- "$WHEELHOUSE")
# Reject even a dangling symlink. Resolve only the parent, never an existing target.
[[ ! -e "$VENV" && ! -L "$VENV" ]] || die "venv already exists: $VENV"
PARENT=$(realpath -e -- "$(dirname -- "$VENV")") || die "venv parent must exist"
VENV="$PARENT/$(basename -- "$VENV")"
[[ ! -e "$VENV" && ! -L "$VENV" ]] || die "venv already exists: $VENV"

cleanup() {
  local rc=$?
  trap - EXIT
  if [[ -n "$WORKTREE" && -d "$WORKTREE" ]]; then
    git -C "$REPO" worktree remove --force "$WORKTREE" >/dev/null 2>&1 ||
      printf 'WARNING: could not unregister private build worktree: %s\n' "$WORKTREE" >&2
  fi
  if [[ -n "$STAGE" ]]; then rm -rf -- "$STAGE"; fi
  if (( rc != 0 )); then
    printf 'INSTALL FAILED (status %s).\n' "$rc" >&2
    if [[ $CREATED == 1 ]]; then
      printf 'Incomplete venv retained for diagnosis: %s\n' "$VENV" >&2
      printf 'Use a fresh --venv path on retry. Do not serve from this venv.\n' >&2
    fi
  fi
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
STAGE=$(mktemp -d -- "$PARENT/.r2o-install.XXXXXXXX") || die "private staging failed"
mkdir -- "$STAGE/home" "$STAGE/tmp" "$STAGE/run" "$STAGE/output"
WORKTREE="$STAGE/source"
git -C "$REPO" -c core.hooksPath=/dev/null worktree add --detach "$WORKTREE" "$COMMIT"

# Use an isolated build environment. The source, host interpreter, host
# utilities, Git checkout and approved lock are the explicit trust roots.
run() {
  local path="/usr/bin:/bin:/usr/local/bin"
  local -a sdk_env=()
  if [[ $CREATED == 1 ]]; then path="$VENV/bin:$path"; fi
  if [[ -n "${SDK:-}" ]]; then
    sdk_env=(ROCM_HOME="$SDK" ROCM_PATH="$SDK" HIP_PATH="$SDK" LD_LIBRARY_PATH="$SDK_LIBS")
  fi
  env -i PATH="$path" HOME="$STAGE/home" TMPDIR="$STAGE/tmp" \
    LANG=C.UTF-8 LC_ALL=C.UTF-8 PYTHONNOUSERSITE=1 \
    PIP_CONFIG_FILE=/dev/null PIP_NO_INDEX=1 PIP_NO_INPUT=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1 \
    CARGO_NET_OFFLINE=true UV_OFFLINE=1 "${sdk_env[@]}" "$@"
}
cd "$STAGE/run"
if [[ -z "$LOCK" ]]; then
  LOCK="$STAGE/default-lock.json"
  git -C "$REPO" show "$COMMIT:$DEFAULT_LOCK" > "$LOCK"
  LOCK_SHA=$(sha256sum -- "$LOCK" | cut -d ' ' -f 1)
fi

log "verify dependency manifest and wheel bytes before installing anything"
run "$PYTHON" -I "$WORKTREE/tools/r2o_install_lock.py" stage \
  "$LOCK" "$LOCK_SHA" "$WHEELHOUSE" "$STAGE/deps"
if [[ -n "$ALU_WHL" ]]; then
  ALU_FILE=$(run "$PYTHON" -I "$WORKTREE/tools/r2o_install_lock.py" alu \
    "$ALU_WHL" "$ALU_SHA" "$STAGE/alu")
fi
if [[ $CHECK_ONLY == 1 ]]; then
  echo "ARTIFACT_CHECK_COMPLETE (no package installed; no dependency or native qualification)"
  exit 0
fi

log "create a fresh isolated Python environment"
# Atomic directory creation protects against existing paths and concurrent runs.
mkdir -- "$VENV" || die "could not reserve fresh venv directory"
CREATED=1
run "$PYTHON" -I -m venv "$VENV"
VP="$VENV/bin/python"
REPORT="$VENV/r2o-install"
mkdir -- "$REPORT" "$REPORT/wheels"
cp -- "$LOCK" "$REPORT/dependency-lock.json"
[[ "$(sha256sum -- "$REPORT/dependency-lock.json" | cut -d ' ' -f 1)" == "$LOCK_SHA" ]] ||
  die "lock changed after staging"
printf '%s\n' "$COMMIT" > "$REPORT/source-commit.txt"
printf '%s\n' "$LOCK_SHA" > "$REPORT/dependency-lock.sha256"
git -C "$REPO" rev-parse "$COMMIT^{tree}" > "$REPORT/source-tree.txt"
"$VP" -I --version > "$REPORT/python-version.txt"

pip_install() {
  run "$VP" -I -m pip --isolated install --no-index --no-deps \
    --require-hashes --only-binary=:all: --no-cache-dir --disable-pip-version-check "$@"
}
log "install only verified locked wheels, including build tools"
pip_install --force-reinstall -r "$STAGE/deps/requirements.lock"
check_dependencies() {
  run "$VP" -I "$WORKTREE/tools/r2o_check_environment.py" \
    "$STAGE/deps/policy.json" "$WORKTREE" "$@"
}
check_dependencies | tee "$REPORT/dependency-check-before.txt"

log "initialize verified ROCm SDK"
run "$VENV/bin/rocm-sdk" init
SITE=$(run "$VP" -I -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
SDK="$SITE/_rocm_sdk_devel"
SDK_LIBS="$SDK/lib:$SITE/_rocm_sdk_core/lib:$SITE/lib"
[[ -x "$SDK/bin/hipcc" ]] || die "locked ROCm SDK compiler missing"
run "$VP" -I -c 'import torch; assert torch.version.hip, "ROCm PyTorch required"'
if ! run "$VP" -I -c 'import amdsmi' 2>/dev/null; then
  # TheRock 10.1 can ship the bare AMD SMI package inside the verified SDK.
  # Do not execute a separate setup.py or resolve another dependency.
  [[ ! -e "$SITE/amdsmi" && ! -L "$SITE/amdsmi" &&
     -d "$SITE/_rocm_sdk_core/share/amd_smi/amdsmi" ]] ||
    die "AMD SMI unavailable; include its compatible wheel in the approved lock"
  cp -a -- "$SITE/_rocm_sdk_core/share/amd_smi/amdsmi" "$SITE/"
fi
run "$VP" -I -c 'import amdsmi; print("amdsmi import OK")'

log "record private build toolchain and exact build profile"
{
  printf 'profile=linux-x86_64-cp312-gfx1030-rocm101\nmax_jobs=%s\n' "$MAX_JOBS"
  printf 'VLLM_TARGET_DEVICE=rocm\nPYTORCH_ROCM_ARCH=gfx1030\nVLLM_GPU_ARCHES=gfx1030\nVLLM_ROCM_GFX1030_WVSPLITK=1\nFETCHCONTENT_FULLY_DISCONNECTED=ON\n'
  run uname -srm
  run git --version
  run "$VP" -I --version
  run "$SDK/bin/hipcc" --version
  run "$VENV/bin/cmake" --version
  run "$VENV/bin/ninja" --version
  run getconf GNU_LIBC_VERSION
  run ld --version
} > "$REPORT/build-toolchain.txt"

log "build from the exact clean commit, without package-index or CMake fetches"
BUILD_VERSION=$(run "$VP" -I "$WORKTREE/tools/r2o_release.py" version "$COMMIT")
[[ -d "$WORKTREE/vllm/third_party/triton_kernels" ]] || die "vendored Triton kernels missing"
(
  cd "$WORKTREE"
  run env VLLM_VERSION_OVERRIDE="$BUILD_VERSION" VLLM_TARGET_DEVICE=rocm VLLM_USE_PRECOMPILED=0 \
    VLLM_USE_PRECOMPILED_RUST=0 VLLM_REQUIRE_RUST_FRONTEND=0 \
    VLLM_ROCM_GFX1030_WVSPLITK=1 PYTORCH_ROCM_ARCH=gfx1030 \
    MAX_JOBS="$MAX_JOBS" FETCHCONTENT_BASE_DIR="$STAGE/cmake-deps" \
    TRITON_KERNELS_SRC_DIR="$WORKTREE/vllm/third_party/triton_kernels" \
    CMAKE_ARGS="-DFETCHCONTENT_FULLY_DISCONNECTED=ON -DVLLM_GPU_ARCHES=gfx1030" \
    "$VP" -s setup.py bdist_wheel -d "$STAGE/output"
) 2>&1 | tee "$REPORT/build.log"
shopt -s nullglob
WHEELS=("$STAGE/output"/vllm-*.whl)
[[ ${#WHEELS[@]} == 1 ]] || die "fresh build must produce exactly one vLLM wheel"
WHL="$REPORT/wheels/$(basename -- "${WHEELS[0]}")"
cp -- "${WHEELS[0]}" "$WHL"

run "$VP" -I "$WORKTREE/tools/r2o_release.py" audit \
  --wheel "$WHL" --source "$WORKTREE" --revision "$COMMIT" \
  --tree "$(cat "$REPORT/source-tree.txt")" --lock "$REPORT/dependency-lock.json" \
  --lock-sha256 "$LOCK_SHA" \
  --output "$REPORT/wheel-audit.json"

# Pin the exact newly built artifact, not an older dist/ wheel.
wheel_requirement() {
  run "$VP" -I -c 'import sys, hashlib, json
from pathlib import Path
p = Path(sys.argv[1]).resolve()
audit = json.loads(Path(sys.argv[2]).read_text())
with p.open("rb") as f:
    digest = hashlib.file_digest(f, "sha256").hexdigest()
if audit["wheel"] != p.name or audit["wheel_sha256"] != digest:
    raise SystemExit("candidate wheel changed after audit")
print(f"{p.as_uri()} --hash=sha256:{digest}")' "$1" "$REPORT/wheel-audit.json" > "$2"
}
wheel_requirement "$WHL" "$STAGE/built.lock"
pip_install -r "$STAGE/built.lock"

log "verify native symbols, registered operators and graph-output ABI"
ROCM_SO="$SITE/vllm/_rocm_C.abi3.so"
[[ -f "$ROCM_SO" ]] || die "ROCm extension missing"
nm -D "$ROCM_SO" > "$REPORT/rocm-symbols.txt"
grep -q wvSplitK "$REPORT/rocm-symbols.txt" || die "wvSplitK symbols missing"
run "$VP" -I - "$BUILD_VERSION" <<'PY'
import sys
from importlib.metadata import version
import torch, triton, vllm, vllm._rocm_C
from vllm.triton_utils.force_first_config import _supported_triton

assert vllm.__version__ == version("vllm") == sys.argv[1], "installed candidate identity mismatch"
assert torch.version.hip, "ROCm PyTorch required"
assert _supported_triton(), "unrecognized AMD Triton distribution"
assert torch.ops._rocm_C.rdna2_graph_output_abi() == 2
for name in ("wvSplitK", "gptq_gemm_rdna2", "gptq_gemm_rdna2_prefill",
             "gemma_rms_norm", "fused_add_gemma_rms_norm"):
    assert callable(getattr(torch.ops._rocm_C, name)), name
print("vLLM", vllm.__version__, "torch", torch.__version__, "Triton", triton.__version__)
PY

EXTRAS=(--with-vllm --vllm-audit "$REPORT/wheel-audit.json")
REPORT_WHEELS=("$(basename -- "$WHL")")
if [[ -n "$ALU_WHL" ]]; then
  log "install and verify the explicitly approved companion"
  printf '%s\n' "$ALU_SHA" > "$REPORT/alu-wheel.sha256"
  ALU_REPORT="$REPORT/wheels/$(basename -- "$ALU_FILE")"
  cp -- "$ALU_FILE" "$ALU_REPORT"
  [[ "$(sha256sum -- "$ALU_REPORT" | cut -d ' ' -f 1)" == "$ALU_SHA" ]] ||
    die "companion changed after staging"
  REPORT_WHEELS+=("$(basename -- "$ALU_REPORT")")
  run "$VP" -I -c 'from pathlib import Path; import sys; print(f"{Path(sys.argv[1]).resolve().as_uri()} --hash=sha256:{sys.argv[2]}")' \
    "$ALU_REPORT" "$ALU_SHA" > "$STAGE/alu.lock"
  pip_install -r "$STAGE/alu.lock"
  run "$VP" -I - <<'PY'
from vllm.v1.attention.backends.alu_policy import load_native
native, reason = load_native()
if native is None:
    raise RuntimeError(reason)
print("ALU decode ABI 3, attention integration ABI 1 and capabilities verified")
PY
  EXTRAS+=(--with-alu --alu-wheel "$ALU_REPORT" --alu-sha256 "$ALU_SHA")
else
  echo "ALU not installed. Core R2O only; supply a qualified companion and SHA-256 for full acceleration."
fi
check_dependencies "${EXTRAS[@]}" | tee "$REPORT/dependency-check-after.txt"
ABI_ARGS=()
if [[ -n "$ALU_WHL" ]]; then
  ABI_ARGS=(--alu-wheel "$ALU_REPORT" --alu-sha256 "$ALU_SHA")
fi
run "$VP" -I "$WORKTREE/tools/r2o_release.py" runtime \
  --wheel "$WHL" --audit "$REPORT/wheel-audit.json" \
  --lock "$REPORT/dependency-lock.json" "${ABI_ARGS[@]}" \
  --output "$REPORT/native-abi.json"
run "$VP" -I -m pip --isolated list --format=json > "$REPORT/installed-packages.json"
(
  cd "$REPORT/wheels"
  sha256sum -- "${REPORT_WHEELS[@]}" > "$REPORT/SHA256SUMS.txt"
)

# Keep the established activation experience. Resolve SDK paths from the
# activated interpreter and replace (rather than append) host ROCm libs.
cat >> "$VENV/bin/activate" <<'ACT'

# R2O verified ROCm SDK runtime environment
_R2O_SITE="$("$VIRTUAL_ENV/bin/python" -I -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
export ROCM_HOME="$_R2O_SITE/_rocm_sdk_devel"
export ROCM_PATH="$ROCM_HOME"
export HIP_PATH="$ROCM_HOME"
export LD_LIBRARY_PATH="$ROCM_HOME/lib:$_R2O_SITE/_rocm_sdk_core/lib:$_R2O_SITE/lib"
unset _R2O_SITE
ACT
# Only this marker means the complete requested install passed all gates.
printf 'source=%s\nlock=%s\nalu=%s\nwheel=%s\nnative_abi=%s\n' \
  "$COMMIT" "$LOCK_SHA" "${ALU_SHA:-none}" \
  "$(sha256sum -- "$WHL" | cut -d ' ' -f 1)" \
  "$(sha256sum -- "$REPORT/native-abi.json" | cut -d ' ' -f 1)" > "$REPORT/INSTALL_COMPLETE"
echo "=== INSTALL_COMPLETE ==="
printf '  venv: %s\n  wheel: %s\n  report: %s\n' "$VENV" "$WHL" "$REPORT"
printf '  next: source %q && bash %q' "$VENV/bin/activate" "$REPO/verify-r2o.sh"
if [[ -z "$ALU_WHL" ]]; then printf ' --core-only'; fi
printf '\n'
printf '  serve: VENV=%q MODEL=/path/to/your-model bash %q\n' "$VENV" "$REPO/serve.sh"
