#!/usr/bin/env bash
# ============================================================================
# install-r2o.sh — one-shot R2O installer (gfx1030 / AMD RDNA2)
#
# Builds R2O (vLLM 0.34 + RDNA2 optimization line) from THIS repo into a
# fresh, self-contained Python 3.12 venv:
#   uv (auto-installed) -> CPython 3.12 -> ROCm SDK 10.1 (pip, TheRock)
#   -> torch 2.13.0+rocm10.1.0 stack -> AMD fork-triton -> R2O wheel -> gates
#
# The recipe mirrors the lab's blessed build/MakeVenv scripts (pinned below).
#
# Usage:
#   ./install-r2o.sh [--venv DIR] [--max-jobs N] [--alu-wheel PATH|URL] [--skip-alu]
#
# After install, activate and serve:
#   source <venv>/bin/activate
#   edit serve.sh: MODEL= and LOG= (or keep defaults)  ->  bash serve.sh
#
# Exit codes: 0 = built + gates passed. Anything else = read the FATAL line.
# ============================================================================
set -uo pipefail

# ---- blessed pins (verified against the shipped 0.12.0 wheel stack) --------
ROCM_SDK_VERSION=${ROCM_SDK_VERSION:-10.1.0}
TORCH_VERSION=${TORCH_VERSION:-2.13.0+rocm10.1.0}
TORCHVISION_VERSION=${TORCHVISION_VERSION:-0.28.0+rocm10.1.0}
TORCHAUDIO_VERSION=${TORCHAUDIO_VERSION:-2.11.0+rocm10.1.0}
TRITON_BRANCH=${TRITON_BRANCH:-669b31ac}
TRITON_VERSION_BASE=${TRITON_VERSION_BASE:-3.8.0}
ROCM_INDEX=${ROCM_INDEX:-https://stable.repo.amd.com/rocm/whl-next/}
ROCM_NIGHTLY_INDEX=${ROCM_NIGHTLY_INDEX:-https://nightly.repo.amd.com/rocm/whl-next/}
GPU_ARCH=${GPU_ARCH:-gfx1030}

VENV="${VENV:-$PWD/r2o-venv}"
MAX_JOBS="${MAX_JOBS:-}"
ALU_WHL="${ALU_WHEEL:-}"
SKIP_ALU=0
REPO="$(cd "$(dirname "$0")" && pwd)"

log() { printf '\n=== [%s] %s\n' "$(date '+%F %T')" "$*"; }
die() { printf '\n!!! FATAL: %s\n' "$*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --venv)      VENV="$2"; shift 2 ;;
    --max-jobs)  MAX_JOBS="$2"; shift 2 ;;
    --alu-wheel) ALU_WHL="$2"; shift 2 ;;
    --skip-alu)  SKIP_ALU=1; shift ;;
    *) die "unknown arg: $1" ;;
  esac
done

[ -f "$REPO/README.md" ] && grep -q "R2O" "$REPO/README.md" || die "run this script from the R2O repo root"
[ -e "$VENV" ] && die "$VENV already exists (refusing to touch an existing venv; pass --venv DIR)"
[ "$(uname -s)-$(uname -m)" = "Linux-x86_64" ] || die "Linux x86_64 required"
[ -n "$MAX_JOBS" ] || MAX_JOBS=$(( $(nproc) > 16 ? 16 : $(nproc) > 2 ? $(nproc) - 2 : 1 ))

log "step 0: preflight"
if [ ! -e /dev/kfd ]; then
  echo "NOTE: /dev/kfd not found — build will proceed, but SERVING needs an AMD ROCm host."
elif ! ls /dev/dri/renderD* >/dev/null 2>&1; then
  echo "WARN: /dev/dri/renderD* missing — add your user to the render/video groups before serving."
fi
grep -qi "gfx1030\|Navi 21" <<<"$(lspci -nn 2>/dev/null || true)" || \
  echo "WARN: no gfx1030/Navi21 GPU detected. R2O builds (kernels compile for gfx1030) but its optimizations only engage on RDNA2 gfx1030 hardware (RX 6800/6900 family, Radeon Pro V620/W6800X/W6900X)."

log "step 1: Python 3.12 + virtualenv (uv)"
if ! command -v uv >/dev/null 2>&1; then
  echo "installing uv (astral.sh installer)…"
  curl -LsSf https://astral.sh/uv/install.sh | sh || die "uv install failed"
  export PATH="$HOME/.local/bin:$PATH"
fi
command -v uv >/dev/null 2>&1 || export PATH="$HOME/.local/bin:$PATH"
uv python install 3.12 || die "uv python install 3.12"
uv venv "$VENV" --python 3.12 --seed --managed-python || die "uv venv"
VP="$VENV/bin/python"
"$VP" -m pip install -U pip >/dev/null || die "pip upgrade"

log "step 2: ROCm SDK $ROCM_SDK_VERSION (pip TheRock)"
"$VP" -m pip install --index-url "$ROCM_INDEX" --extra-index-url "$ROCM_NIGHTLY_INDEX" \
  "rocm[libraries,devel,device-$GPU_ARCH]==$ROCM_SDK_VERSION" || die "rocm sdk"
"$VENV/bin/rocm-sdk" init || die "rocm-sdk init"

log "step 3: torch stack"
"$VP" -m pip install --index-url "$ROCM_INDEX" --extra-index-url "$ROCM_NIGHTLY_INDEX" \
  "torch[device-$GPU_ARCH]==$TORCH_VERSION" \
  "torchvision[device-$GPU_ARCH]==$TORCHVISION_VERSION" \
  "torchaudio[device-$GPU_ARCH]==$TORCHAUDIO_VERSION" || die "torch stack"

log "step 4: build tools"
"$VP" -m pip install -U packaging 'cmake<4' ninja 'wheel==0.48.0' 'setuptools<80' pybind11==3.0.4 Cython || die "build tools"

log "step 5: amd_smi (from SDK)"
SDK_CORE_DIR=$("$VP" -c 'import _rocm_sdk_core, os; print(os.path.dirname(_rocm_sdk_core.__file__))')
if ! "$VP" -c "import amdsmi" 2>/dev/null; then
  if [ -f "$SDK_CORE_DIR/share/amd_smi/setup.py" ] || [ -f "$SDK_CORE_DIR/share/amd_smi/pyproject.toml" ]; then
    "$VP" -m pip install "$SDK_CORE_DIR/share/amd_smi" >/dev/null || die "amd_smi"
  elif [ -d "$SDK_CORE_DIR/share/amd_smi/amdsmi" ]; then
    # SDK >= 10.1 ships amd_smi as a BARE package (no build backend) — install by copy
    cp -a "$SDK_CORE_DIR/share/amd_smi/amdsmi" "$("$VP" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/"
  else
    die "amd_smi: unknown SDK layout under $SDK_CORE_DIR/share/amd_smi"
  fi
fi
"$VP" -c "import amdsmi; print('amdsmi ok')" || die "amdsmi import"

log "step 6: AMD fork-triton ${TRITON_VERSION_BASE}+git${TRITON_BRANCH}"
TRITON_WHL=""; TRITON_FROM=""
for IDX in "$ROCM_INDEX" "$ROCM_NIGHTLY_INDEX"; do
  W=$(timeout 60 curl -sL "${IDX%/}/triton/" \
    | grep -oE "triton-${TRITON_VERSION_BASE}%2Bgit${TRITON_BRANCH:0:8}[^\"<]*-cp312-cp312-[^\"]*linux[^\"<]*\.whl" | head -1)
  [ -z "$W" ] || { TRITON_WHL="$W"; TRITON_FROM=$IDX; break; }
done
[ -n "$TRITON_WHL" ] || die "no prebuilt fork-triton wheel found for cp312 on the AMD indexes (branch $TRITON_BRANCH)"
"$VP" -m pip install "${TRITON_FROM%/}/triton/$TRITON_WHL" || die "triton wheel install"
# Protect the fork triton from later pip calls re-resolving TheRock's triton
SP=$("$VP" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
TORCH_DI=$(ls -d "$SP"/torch-*.dist-info 2>/dev/null | head -1)
if [ -n "$TORCH_DI" ] && grep -q '^Requires-Dist: triton' "$TORCH_DI/METADATA"; then
  sed -i '/^Requires-Dist: triton/d' "$TORCH_DI/METADATA"
  sed -i "s|^\\(${TORCH_DI##*/}/METADATA\\),.*|\\1,,|" "$TORCH_DI/RECORD"
  echo "torch METADATA triton requirement removed (fork triton protected)"
fi
"$VP" -c "import triton; print('triton', triton.__version__)" || die "triton import"

log "step 7: rust — not required (ROCm source builds ship the Python frontend; the reference wheel contains no Rust artifacts)"

log "step 8: vLLM requirements (preserves the pinned torch/triton stack)"
"$VP" -m pip install -r "$REPO/requirements/rocm.txt" || die "requirements"

log "step 9: build R2O wheel (WVSPLITK=1, vendored triton_kernels, PYTORCH_ROCM_ARCH=$GPU_ARCH, MAX_JOBS=$MAX_JOBS)"
cd "$REPO" || die
export PATH="$VENV/bin:$PATH"
# The full installer always builds wvSplitK capability; do not change the
# operator's runtime A/B setting in this process or its later import checks.
export TRITON_KERNELS_SRC_DIR="$REPO/vllm/third_party/triton_kernels"
[ -d "$TRITON_KERNELS_SRC_DIR" ] || die "vendored triton_kernels missing in this clone (repo incomplete?)"
export PYTORCH_ROCM_ARCH="$GPU_ARCH"
export MAX_JOBS CCACHE_NOHASHDIR=true
VLLM_ROCM_GFX1030_WVSPLITK=1 "$VP" setup.py bdist_wheel -d "$REPO/dist" || die "bdist_wheel (build log above)"
WHL=$(ls -t "$REPO"/dist/vllm-*.whl 2>/dev/null | head -1)
[ -n "$WHL" ] || die "no wheel produced"
echo "wheel: $WHL"; sha256sum "$WHL"
"$VP" -m pip install --no-build-isolation --no-deps "$WHL" || die "wheel install"

log "step 10: self-contained activate (SDK runtime env)"
if ! grep -q "TheRock ROCm SDK runtime env" "$VENV/bin/activate"; then
  cat >> "$VENV/bin/activate" <<'ACT'

# --- TheRock ROCm SDK runtime env (appended by install-r2o.sh) ---
_SITE="$(python -c "import sysconfig; print(sysconfig.get_paths()[\"purelib\"])")"
export ROCM_HOME="$_SITE/_rocm_sdk_devel"
export ROCM_PATH="$ROCM_HOME"
export HIP_PATH="$ROCM_HOME"
export LD_LIBRARY_PATH="$_SITE/_rocm_sdk_devel/lib:$_SITE/_rocm_sdk_core/lib:$_SITE/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ACT
fi

log "step 11: gate — R2O kernels actually compiled in"
# NOTE: run from /tmp — inside the repo dir, sys.path[0] is the SOURCE tree
# (no .so files) and shadows the installed package.
SP_DIR=$("$VP" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
ROCM_SO="$SP_DIR/vllm/_rocm_C.abi3.so"
[ -f "$ROCM_SO" ] || die "KERNEL GATE FAILED — $ROCM_SO missing (extension not built?)"
NMSYM=$(nm -D "$ROCM_SO" | grep -cE "wvSplitK" || true)
echo "wvSplitK symbols: $NMSYM"
[ "$NMSYM" -gt 0 ] || die "KERNEL GATE FAILED — R2O wvSplitK kernels missing from _rocm_C (built without WVSPLITK=1?)"
for sym in gptq_gemm_rdna2 rdna2_graph_output_abi gemma_rms_norm; do
  echo "$sym: $(nm -D "$ROCM_SO" | grep -c "$sym" || true)"
done
( cd /tmp && "$VP" -c "import vllm, vllm._rocm_C, torch; assert torch.ops._rocm_C.rdna2_graph_output_abi() == 2; print('import ok:', vllm.__version__)" ) || die "installed-package import or RDNA2 independent-output ABI gate failed"

log "step 12: alu_attn (attention/GDN kernels + platform plugin)"
if [ "$SKIP_ALU" = "1" ]; then
  echo "SKIPPED by request — full optimizations require the alu_attn wheel."
elif [ -n "$ALU_WHL" ]; then
  case "$ALU_WHL" in
    http*) curl -fL -o /tmp/alu_attn.whl "$ALU_WHL" && ALU_WHL=/tmp/alu_attn.whl ;;
  esac
  "$VP" -m pip install --no-deps "$ALU_WHL" || die "alu_attn install"
  "$VP" -c "import alu_attn; print('alu_attn', alu_attn.__version__)" || die "alu_attn import"
elif "$VP" -c "import alu_attn" 2>/dev/null; then
  "$VP" -c "import alu_attn; print('alu_attn', alu_attn.__version__, 'already installed')"
else
  echo "──────────────────────────────────────────────────────────────"
  echo " alu_attn wheel NOT installed — the R2O build itself is done."
  echo " For FULL optimizations download alu_attn (cp312):"
  echo "   • attached as an asset on THIS repo's Releases page, or"
  echo "   • from the ALU repository releases"
  echo " then re-run:"
  echo "   $VP -m pip install --no-deps /path/to/alu_attn-<ver>-cp312-cp312-linux_x86_64.whl"
  echo "──────────────────────────────────────────────────────────────"
fi

log "step 13: import smoke"
( cd /tmp && "$VP" -c "import vllm, torch; print('vllm', vllm.__version__); print('torch', torch.__version__)" ) || die "import smoke"
[ -e /dev/kfd ] && "$VP" -c "import torch; print('gpus visible:', torch.cuda.device_count())" || echo "(no /dev/kfd — GPU check skipped)"

echo
echo "=== INSTALL_COMPLETE ==="
echo "  venv   : $VENV"
echo "  wheel  : $WHL"
echo "  next   : source $VENV/bin/activate && bash $REPO/verify-r2o.sh"
echo "  serve  : MODEL=/path/to/your-model bash $REPO/serve.sh   (knobs: PORT TP GMU MTP NOYARN LOG)"
