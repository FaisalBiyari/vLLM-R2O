bash <<'BASH'
set -uo pipefail

###############################################################################
# Speculative decoding (MTP).
#   MTP_K=0  -> speculation off (plain decode)
#   MTP_K=N  -> N draft tokens, N>=1 (default 2). No cap is applied: whatever
#               you request is passed straight to the engine. Deeper K re-runs
#               the MTP head per step - see README for measured guidance.
###############################################################################
MTP_K="${MTP_K:-2}"
EXTRA_ARGS=()
if [ "$MTP_K" -ge 1 ]; then
  EXTRA_ARGS+=(--speculative-config "{\"method\":\"mtp\",\"disable_eagle_block_drop\":true,\"num_speculative_tokens\":${MTP_K}}")
fi

source <VENV> &&

mkdir -p \
  <CACHE> \
  <CACHE> &&

env \
  -u ROCP_TOOL_ATTACH \
  -u LD_PRELOAD \
  -u PYTHONPATH \
  -u PYTHONHOME \
  -u HIP_VISIBLE_DEVICES \
  -u CUDA_VISIBLE_DEVICES \
  -u GPU_DEVICE_ORDINAL \
  -u HSA_DISABLE_CACHE \
  -u PYTORCH_ALLOC_CONF \
  -u PYTORCH_CUDA_ALLOC_CONF \
  -u VLLM_ROCM_TUNABLEOP_EXPLICIT_LOAD \
  -u VLLM_ROCM_TUNABLEOP_EXPLICIT_FILE_PATTERN \
  -u PYTORCH_TUNABLEOP_FILENAME \
  -u PYTORCH_TUNABLEOP_UNTUNED_FILENAME \
  -u VLLM_ROCM_GFX1030_CUSTOM_AR \
  -u VLLM_ROCM_GFX1030_QUICK_REDUCE \
  -u VLLM_ROCM_GFX1030_QUICK_REDUCE_SO \
  PYTHONNOUSERSITE=1 \
  PYTHONPATH=<OLD_TREE> \
  ROCM_HOME=<VENV> \
  LD_LIBRARY_PATH=<VENV> \
  VLLM_TARGET_DEVICE=rocm \
  PYTORCH_ROCM_ARCH=gfx1030 \
  HSA_OVERRIDE_GFX_VERSION=10.3.0 \
  ROCR_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  HIP_FORCE_DEV_KERNARG=1 \
  TORCH_BLAS_PREFER_HIPBLASLT=0 \
  PYTORCH_TUNABLEOP_ENABLED=0 \
  PYTORCH_TUNABLEOP_TUNING=0 \
  PYTORCH_TUNABLEOP_RECORD_UNTUNED=0 \
  PYTORCH_TUNABLEOP_EXPLICIT_LOAD=0 \
  VLLM_ROCM_USE_SKINNY_GEMM=1 \
  VLLM_ROCM_GFX1030_WIDE_UA=1 \
  VLLM_ROCM_GFX1030_SPLITKV=1 \
  VLLM_ROCM_GFX1030_GDN_STATIC_WINNERS=1 \
  VLLM_TRITON_FORCE_FIRST_CONFIG=1 \
  VLLM_USE_NCCL_SYMM_MEM=0 \
  VLLM_USE_DEEP_GEMM=0 \
  VLLM_USE_FLASHINFER_SAMPLER=0 \
  OMP_NUM_THREADS=8 \
  TOKENIZERS_PARALLELISM=false \
  TORCHINDUCTOR_BUNDLE_TRITON_INTO_FX_GRAPH_CACHE=0 \
  TORCHINDUCTOR_CACHE_DIR=<CACHE> \
  TRITON_CACHE_DIR=<CACHE> \
  <VENV> serve \
  <MODEL> \
  --served-model-name localhost/Qwen3.8-27B \
  --block-size 1024 \
  --dtype float16 \
  --kv-cache-dtype float16 \
  --tensor-parallel-size 8 \
  --gpu-memory-utilization 0.92 \
  --max-model-len 262144 \
  --max-num-seqs 3 \
  --enable-prefix-caching \
  --mamba-cache-mode align \
  --prefix-match-unit 64 \
  --prefix-cache-retention-interval 1024 \
  --enable-mamba-fine-grained-prefix-cache \
  --enable-chunked-prefill \
  --max-num-batched-tokens 8192 \
  --disable-custom-all-reduce \
  --trust-remote-code \
  --language-model-only \
  --skip-mm-profiling \
  --generation-config auto \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"preserve_thinking":true}' \
  --compilation-config '{"mode":3,"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --chat-template <MODEL>/chat_template.jinja \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
  --enable-per-request-metrics \
  --enable-force-include-usage \
  --enable-prompt-tokens-details \
  --host 0.0.0.0 \
  --port 8000
BASH
