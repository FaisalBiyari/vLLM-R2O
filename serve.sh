#!/usr/bin/env bash
# R2O-0.12.0 : R2O gfx1030 delta (from R2O-0.11.1) ported onto vLLM v0.34.0.
# Ported from the 0.11.1 Qwen3.8-27B FP16 reference profile.
#
# 0.34 deltas vs the 0.11.1 reference:
#   - wheel is self-contained (no PYTHONPATH source-tree shadowing)
#   - QuickReduce is opt-in and requires an explicit, compatible R2O ABI 1 binary
#   - --no-disable-custom-all-reduce -> --enable-custom-all-reduce (0.34 flag)
#   - SITE resolved via sysconfig (cp312)
# Knobs: PORT (8000) | TP (4) | GU (0,1,2,3) | GMU (0.92) | MTP (2|0) | NOYARN (1=262K plain)
# Management: bash serve.sh status|stop|logs (same PORT and R2O_STATE_DIR).
# Default: follow private log; --detach starts without following.

set -euo pipefail
set +x
umask 077
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
die() { log "FATAL: $*"; exit 1; }

# Launch-only Boolean grammar matches vllm/r2o_env.py.
r2o_bool() {
  local name="$1" value="$2" LC_ALL=C
  value="${value,,}"
  if [[ "$value" =~ ^[[:space:]]*(1|true|yes|on)[[:space:]]*$ ]]; then
    echo 1
  elif [[ "$value" =~ ^[[:space:]]*(0|false|no|off)?[[:space:]]*$ ]]; then
    echo 0
  else
    echo "$name: expected 1/0, true/false, yes/no, or on/off" >&2
    return 1
  fi
}

REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
PORT="${PORT:-8000}"
[[ "$PORT" =~ ^[1-9][0-9]{0,4}$ ]] && (( PORT <= 65535 )) || die "PORT must be 1..65535"
STATE_DIR="${R2O_STATE_DIR:-${XDG_STATE_HOME:-$HOME/.local/state}/vllm-r2o}"
CONTROL_PYTHON=$(command -v python3) || die "trusted host Python 3 required"
CONTROL=(env -u LD_PRELOAD -u LD_LIBRARY_PATH -u PYTHONPATH -u PYTHONHOME
         "$CONTROL_PYTHON" -I -S "$REPO_DIR/tools/r2o_serve_supervisor.py")
CONTROL_ARGS=(--state-dir "$STATE_DIR" --port "$PORT"
              --grace "${R2O_STOP_GRACE:-30}" --wait "${R2O_STOP_WAIT:-45}")
DETACH=()
case "${1:-}" in
  status|stop|logs)
    [[ $# == 1 ]] || die "management commands accept no extra arguments"
    exec "${CONTROL[@]}" "$1" "${CONTROL_ARGS[@]}"
    ;;
  --help|-h)
    echo "Usage: MODEL=/path/to/model bash serve.sh [--detach]"
    echo "       PORT=8000 bash serve.sh status|stop|logs"
    echo "See docs/R2O_SERVING_SECURITY.md for network, authentication and state settings."
    exit 0 ;;
  --detach) DETACH=(--detach); shift ;;
  "") ;;
  *) die "unknown command: $1" ;;
esac
[[ $# == 0 ]] || die "unexpected launcher arguments"
[[ $EUID != 0 ]] || die "run serving as an unprivileged user"
VENV="${VENV-$REPO_DIR/r2o-venv}"
[ -n "$VENV" ] && [ -x "$VENV/bin/vllm" ] || die "no R2O venv found (run ./install-r2o.sh first, or set VENV=/path/to/venv)"
VENV="$(cd -- "$VENV" && pwd -P)"
if [[ -e "$VENV/r2o-install" && ! -f "$VENV/r2o-install/INSTALL_COMPLETE" ]]; then
  die "incomplete verified installation; use a qualified venv"
fi
TP="${TP:-4}"
[[ "$TP" =~ ^[1-9][0-9]{0,3}$ ]] || die "TP must be a positive decimal integer"
GU="${GU:-0,1,2,3}"
GMU="${GMU:-0.92}"
MTP="${MTP:-0}"
NOYARN=$(r2o_bool NOYARN "${NOYARN-0}") || exit 1
[[ "$MTP" =~ ^(0|[1-9][0-9]*)$ ]] || die "MTP must be a non-negative integer"
HOST_TAG=$(hostname -s | tr 'A-Z' 'a-z')
CACHE_BASE="${R2O_CACHE_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/vllm-r2o/$HOST_TAG/tp$TP}"
DEFAULT_COMPILE_CONFIG='{"mode":3,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,3,4,5,6,7,8,9]}'
LOG_ARGS=()
if [[ -n "${LOG:-}" ]]; then LOG_ARGS=(--log "$LOG"); fi

SITE=$(env -u LD_PRELOAD -u LD_LIBRARY_PATH -u PYTHONPATH -u PYTHONHOME \
  "$VENV/bin/python" -I -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])') \
  || die "venv python broken"

if [ "$NOYARN" = "1" ]; then
  MAX_LEN=262144
  HF_OVR=""
  YARN_ARGS=()
else
  MAX_LEN=524288
  HF_OVR='{"text_config": {"max_position_embeddings": 524288, "rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "yarn", "factor": 2.0, "original_max_position_embeddings": 262144}}}'
  YARN_ARGS=(--hf-overrides "$HF_OVR")
fi

if [ "$MTP" != "0" ]; then
  SPEC_ARGS=(--speculative-config "{\"method\":\"mtp\",\"disable_eagle_block_drop\":true,\"num_speculative_tokens\":$MTP}")
else
  SPEC_ARGS=()
fi

MODEL="${MODEL:?set MODEL=/path/to/your/model before running serve.sh}"
[[ "$MODEL" != -* ]] || die "MODEL must not start with an option prefix"

log "launch: R2O-0.12.0 (vllm 0.34 base) TP=$TP GU=$GU PORT=$PORT MTP=$MTP MAX_LEN=$MAX_LEN"
# Inherit explicit architecture overrides verbatim; serving has no spoof default.
exec "${CONTROL[@]}" start "${CONTROL_ARGS[@]}" "${LOG_ARGS[@]}" "${DETACH[@]}" -- env \
  -u ROCP_TOOL_ATTACH \
  -u LD_PRELOAD -u PYTHONPATH -u PYTHONHOME \
  -u HIP_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES \
  -u GPU_DEVICE_ORDINAL \
  PYTHONNOUSERSITE=1 \
  PYTHONUNBUFFERED=1 \
  ROCM_HOME="$SITE/_rocm_sdk_devel" \
  ROCM_PATH="$SITE/_rocm_sdk_devel" \
  HIP_PATH="$SITE/_rocm_sdk_devel" \
  LD_LIBRARY_PATH="$SITE/_rocm_sdk_devel/lib:$SITE/_rocm_sdk_core/lib:$SITE/lib" \
  VLLM_TARGET_DEVICE=rocm \
  ROCR_VISIBLE_DEVICES="$GU" \
  HIP_FORCE_DEV_KERNARG="${HIP_FORCE_DEV_KERNARG-1}" \
  NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE-0}" \
  VLLM_SKIP_P2P_CHECK=0 \
  VLLM_ROCM_GFX1030_CUSTOM_AR="${VLLM_ROCM_GFX1030_CUSTOM_AR-0}" \
  VLLM_ROCM_GFX1030_QUICK_REDUCE="${VLLM_ROCM_GFX1030_QUICK_REDUCE-0}" \
  VLLM_ROCM_QUICK_REDUCE_QUANTIZATION="${VLLM_ROCM_QUICK_REDUCE_QUANTIZATION-NONE}" \
  VLLM_ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16="${VLLM_ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16-False}" \
  TORCH_BLAS_PREFER_HIPBLASLT="${TORCH_BLAS_PREFER_HIPBLASLT-0}" \
  PYTORCH_TUNABLEOP_ENABLED="${PYTORCH_TUNABLEOP_ENABLED-0}" \
  PYTORCH_TUNABLEOP_TUNING="${PYTORCH_TUNABLEOP_TUNING-0}" \
  PYTORCH_TUNABLEOP_RECORD_UNTUNED="${PYTORCH_TUNABLEOP_RECORD_UNTUNED-0}" \
  PYTORCH_TUNABLEOP_EXPLICIT_LOAD="${PYTORCH_TUNABLEOP_EXPLICIT_LOAD-0}" \
  VLLM_ROCM_USE_SKINNY_GEMM="${VLLM_ROCM_USE_SKINNY_GEMM-1}" \
  VLLM_ROCM_GFX1030_WVSPLITK="${VLLM_ROCM_GFX1030_WVSPLITK-1}" \
  VLLM_ROCM_GFX1030_WIDE_UA="${VLLM_ROCM_GFX1030_WIDE_UA-1}" \
  VLLM_ROCM_GFX1030_SPLITKV="${VLLM_ROCM_GFX1030_SPLITKV-1}" \
  VLLM_ROCM_GFX1030_GDN_STATIC_WINNERS="${VLLM_ROCM_GFX1030_GDN_STATIC_WINNERS-1}" \
  VLLM_TRITON_FORCE_FIRST_CONFIG="${VLLM_TRITON_FORCE_FIRST_CONFIG-1}" \
  VLLM_USE_NCCL_SYMM_MEM="${VLLM_USE_NCCL_SYMM_MEM-0}" \
  VLLM_USE_DEEP_GEMM="${VLLM_USE_DEEP_GEMM-0}" \
  VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER-0}" \
  OMP_NUM_THREADS="${OMP_NUM_THREADS-8}" \
  TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM-false}" \
  TORCHINDUCTOR_BUNDLE_TRITON_INTO_FX_GRAPH_CACHE="${TORCHINDUCTOR_BUNDLE_TRITON_INTO_FX_GRAPH_CACHE-0}" \
  VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT-$CACHE_BASE/vllm}" \
  TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR-$CACHE_BASE/torchinductor}" \
  TRITON_CACHE_DIR="${TRITON_CACHE_DIR-$CACHE_BASE/triton}" \
  "$VENV/bin/vllm" serve \
  "$MODEL" \
  --served-model-name "${R2O_SERVED_NAME:-qwen3.8-27b}" \
  --block-size "${R2O_BLOCK_SIZE:-1024}" \
  --dtype float16 \
  --kv-cache-dtype float16 \
  --tensor-parallel-size "$TP" \
  --enable-custom-all-reduce \
  --gpu-memory-utilization "$GMU" \
  --max-model-len "$MAX_LEN" \
  --max-num-seqs "${R2O_MAX_NUM_SEQS:-2}" \
  --enable-prefix-caching \
  --mamba-cache-mode align \
  --prefix-match-unit 64 \
  --prefix-cache-retention-interval 1024 \
  --enable-mamba-shared-prefix-checkpoint \
  --enable-chunked-prefill \
  --max-num-batched-tokens "${R2O_MAX_NUM_BATCHED_TOKENS:-8192}" \
  "${YARN_ARGS[@]}" \
  --skip-mm-profiling \
  --language-model-only \
  --generation-config auto \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"preserve_thinking":true}' \
  --compilation-config "${R2O_COMPILE_CONFIG:-$DEFAULT_COMPILE_CONFIG}" \
  "${SPEC_ARGS[@]}" \
  --chat-template "$MODEL/chat_template.jinja" \
  --enable-per-request-metrics \
  --enable-force-include-usage \
  --enable-prompt-tokens-details
