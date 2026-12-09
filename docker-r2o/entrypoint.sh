#!/usr/bin/env bash
# R2O gfx1030 image entrypoint.
#
#   docker run ... r2o-gfx1030:0.11.0 /path/to/model [extra vllm serve args...]
#
# Defaults target the reference RDNA2 setup (Qwen3.8-27B GPTQ-4bit, TP4);
# override anything via extra args or R2O_ env vars. Extra args are APPENDED
# last, so they override the defaults (argparse last-wins).
set -euo pipefail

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

if [ "${1:-}" = "--version" ] || [ -z "${1:-}" ]; then
  /opt/venv/bin/vllm --version
  echo "R2O 0.11.0 (vLLM 0.31.0, ALU Attention 0.7.1) - RDNA2/gfx1030 serving image"
  echo "Usage: r2o-gfx1030 /path/to/model [vllm serve args...]"
  exit 0
fi

MODEL="$1"; shift

GPUS="${R2O_TP:-4}"
PORT="${R2O_PORT:-8000}"
SERVED="${R2O_SERVED_NAME:-r2o-gfx1030}"

# Hybrid-attention (linear-attention) models — e.g. the reference
# Qwen3.8-27B — need the mamba-cache alignment flags for correct ALU/
# prefix-caching interplay. OFF by default (dense models must not get them);
# enable with R2O_MAMBA=1.
MAMBA=$(r2o_bool R2O_MAMBA "${R2O_MAMBA-0}")
if [ "$MAMBA" = "1" ]; then
  MAMBA_ARGS=(
    --mamba-cache-mode "${R2O_MAMBA_MODE:-align}"
    --prefix-match-unit "${R2O_PREFIX_UNIT:-64}"
    --prefix-cache-retention-interval "${R2O_PREFIX_RETENTION:-1024}"
    --enable-mamba-shared-prefix-checkpoint
  )
else
  MAMBA_ARGS=()
fi

# The reference model (Qwen3.8-27B) is a MULTIMODAL architecture
# (Qwen3_5ForConditionalGeneration). Serving it text-only REQUIRES
# --language-model-only (strips the vision tower); without it, text
# generation is garbled at any temperature. ON by default (the reference
# setup); set R2O_LM_ONLY=0 for dense-text models that reject the flag.
LM_ONLY=$(r2o_bool R2O_LM_ONLY "${R2O_LM_ONLY-1}")
if [ "$LM_ONLY" = "1" ]; then
  LM_ARGS=(--language-model-only)
else
  LM_ARGS=()
fi

# The validated production reference runs EAGER (compilation mode 0) with
# FULL_DECODE_ONLY cudagraphs. The vLLM default (inductor compile, mode 3)
# is a correctness risk on this stack — match the proven config; override
# with an extra --compilation-config arg if you want different.
if [ -z "${R2O_COMPILE_CONFIG:-}" ]; then
  COMPILE_ARGS=(--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,3,4,5,6,7,8,9]}')
else
  COMPILE_ARGS=(--compilation-config "$R2O_COMPILE_CONFIG")
fi

exec /opt/venv/bin/vllm serve "$MODEL" \
  --served-model-name "$SERVED" \
  --block-size 1024 \
  --dtype float16 \
  --kv-cache-dtype float16 \
  --tensor-parallel-size "$GPUS" \
  --no-disable-custom-all-reduce \
  --gpu-memory-utilization "${R2O_GPU_UTIL:-0.92}" \
  --max-model-len "${R2O_MAX_MODEL_LEN:-262144}" \
  --max-num-seqs "${R2O_MAX_NUM_SEQS:-8}" \
  --enable-prefix-caching \
  "${MAMBA_ARGS[@]}" \
  --enable-chunked-prefill \
  --max-num-batched-tokens 32768 \
  "${LM_ARGS[@]}" \
  "${COMPILE_ARGS[@]}" \
  --trust-remote-code \
  --skip-mm-profiling \
  --host 0.0.0.0 \
  --port "$PORT" \
  "$@"
