#!/usr/bin/env bash
# verify-r2o.sh — prove an R2O install is complete and optimizations are armed.
# Run INSIDE the activated venv (or pass VENV=...):
#   source /path/to/r2o-venv/bin/activate && bash verify-r2o.sh
set -uo pipefail
PY="${PYTHON:-$(command -v python)}"
pass=0; fail=0
ok()  { echo "  PASS  $1"; pass=$((pass+1)); }
bad() { echo "  FAIL  $1"; fail=$((fail+1)); }

echo "== 1. stack versions =="
"$PY" - <<'PY' || exit 1
import vllm, torch, triton
print("  vllm  ", vllm.__version__)
print("  torch ", torch.__version__)
print("  triton", triton.__version__)
PY

echo "== 2. R2O kernels in vllm._rocm_C =="
NAMES=$("$PY" -c "import vllm._rocm_C as c; print(c.__file__)")
NM=$(nm -D "$NAMES" 2>/dev/null)
for sym in wvSplitK gptq_gemm_rdna2 rdna2_graph_output_abi gemma_rms_norm; do
  n=$(grep -c "$sym" <<<"$NM")
  [ "$n" -gt 0 ] && ok "$sym present ($n)" || bad "$sym MISSING"
done

"$PY" -c 'import torch, vllm._rocm_C; assert torch.ops._rocm_C.rdna2_graph_output_abi() == 2' \
  && ok "RDNA2 independent-output ABI 2" || bad "RDNA2 independent-output ABI 2 missing"

echo "== 3. in-tree R2O python modules =="
"$PY" -c "import vllm.v1.attention.backends.alu_attn" 2>/dev/null && ok "alu_attn backend module" || bad "alu_attn backend module"
"$PY" -c "import vllm.model_executor.kernels.linear.mixed_precision.rdna2_w4a16" 2>/dev/null && ok "rdna2_w416 W4A16 dispatch" || bad "rdna2_w4a16 dispatch"
"$PY" -c "import vllm.triton_utils.force_first_config" 2>/dev/null && ok "force-first Triton config" || bad "force-first config"

echo "== 4. alu_attn package (full optimizations dependency) =="
if "$PY" - <<'PY'
from vllm.v1.attention.backends.alu_policy import load_native
import torch

native, reason = load_native()
if native is None:
    raise SystemExit(f"ALU attention unavailable: {reason}")
from vllm.v1.attention.backends.alu_policy import device_reason
if not torch.cuda.is_available():
    raise SystemExit("ALU runtime qualification requires visible ROCm GPUs")
for i in range(torch.cuda.device_count()):
    reason = device_reason(torch.device("cuda", i))
    if reason:
        raise SystemExit(reason)
import alu_attn
print(f"  alu_attn {alu_attn.__version__}: decode ABI 3, integration ABI 1")
PY
then
  ok "ALU native attention ABI and visible GPU architecture"
else
  bad "ALU full-profile gate unavailable (automatic attention selection may fall back)"
fi

echo "== 5. gfx1030 environment switches =="
for v in VLLM_ROCM_GFX1030_WVSPLITK VLLM_ROCM_GFX1030_WIDE_UA VLLM_ROCM_GFX1030_SPLITKV \
         VLLM_ROCM_GFX1030_CUSTOM_AR VLLM_ROCM_GFX1030_QUICK_REDUCE VLLM_ROCM_USE_SKINNY_GEMM \
         VLLM_TRITON_FORCE_FIRST_CONFIG VLLM_ROCM_GFX1030_GDN_STATIC_WINNERS \
         VLLM_ROCM_GFX1030_GPTQ_GRAPH; do
  "$PY" -c "import vllm.envs as e; getattr(e, '$v')" 2>/dev/null && ok "$v" || bad "$v unknown to vllm.envs"
done

echo "== 6. GPU visibility =="
GC=$("$PY" -c "import torch;print(torch.cuda.device_count())" 2>/dev/null || echo 0)
if [ "${GC:-0}" -gt 0 ]; then
  ok "$GC GPU(s) visible; archs: $("$PY" -c "import torch;print({torch.cuda.get_device_properties(i).gcnArchName for i in range(torch.cuda.device_count())})" 2>/dev/null)"
else
  bad "no GPUs visible (build-only environment? serving requires gfx1030)"
fi

echo "== 7. requested QuickReduce native interface =="
if [ "${VLLM_ROCM_GFX1030_QUICK_REDUCE:-0}" = 1 ] || \
   [ "${VLLM_ROCM_QUICK_REDUCE_QUANTIZATION:-NONE}" != NONE ]; then
  if "$PY" - <<'PY'
import os
from vllm.distributed.device_communicators.quick_all_reduce import (
    _check_native_api, _load_gfx1030_external_qr,
)
from vllm.distributed.device_communicators.quick_reduce_policy import ROCM_PROFILE

if os.getenv("VLLM_ROCM_GFX1030_QUICK_REDUCE", "0") == "1":
    native = _load_gfx1030_external_qr()
else:
    from vllm import _custom_ops as native
    _check_native_api(native, ROCM_PROFILE)
print(f"  QR ABI {native.qr_abi_version()}: {native.qr_profile()}")
print(f"  native byte capacity: {native.qr_max_size()}")
PY
  then
    ok "requested QuickReduce ABI 1 import (group and GPU qualification still required)"
  else
    bad "requested QuickReduce binary is incompatible; serving will use RCCL"
  fi
else
  echo "  INFO  QuickReduce not requested; ROCm serving uses RCCL"
fi

echo
echo "RESULT: $pass pass / $fail fail"
echo "Runtime qualification is separate: check actual selected layer backends and"
echo "native kernel traces, differential outputs, graph replay and performance."
echo "A capability report, import or native ABI match alone does not prove execution."
[ "$fail" -eq 0 ]
