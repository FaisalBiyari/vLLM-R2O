#!/usr/bin/env bash
# verify-r2o.sh — check the installed interfaces and parsed startup requests.
# Run INSIDE the activated venv (or pass PYTHON=/path/to/venv/bin/python):
#   source /path/to/r2o-venv/bin/activate && bash verify-r2o.sh
set -uo pipefail
CORE_ONLY=0
case "${1:-}" in
  --core-only) CORE_ONLY=1; shift ;;
  --help|-h) echo "Usage: verify-r2o.sh [--core-only]"; exit 0 ;;
esac
[[ $# == 0 ]] || { echo "ERROR: unexpected verification argument" >&2; exit 2; }
PY="${PYTHON:-$(command -v python)}"
pass=0; fail=0
ok()  { echo "  PASS  $1"; pass=$((pass+1)); }
bad() { echo "  FAIL  $1"; fail=$((fail+1)); }

echo "== 1. stack versions =="
"$PY" -I - <<'PY' || exit 1
import vllm, torch, triton
print("  vllm  ", vllm.__version__)
print("  torch ", torch.__version__)
print("  triton", triton.__version__)
PY

echo "== 2. R2O kernels in vllm._rocm_C =="
NAMES=$("$PY" -I -c "import vllm._rocm_C as c; print(c.__file__)")
NM=$(nm -D "$NAMES" 2>/dev/null)
for sym in wvSplitK gptq_gemm_rdna2 rdna2_graph_output_abi gemma_rms_norm; do
  n=$(grep -c "$sym" <<<"$NM")
  [ "$n" -gt 0 ] && ok "$sym present ($n)" || bad "$sym MISSING"
done

"$PY" -I -c 'import torch, vllm._rocm_C; assert torch.ops._rocm_C.rdna2_graph_output_abi() == 2' \
  && ok "RDNA2 independent-output ABI 2" || bad "RDNA2 independent-output ABI 2 missing"

echo "== 3. in-tree R2O python modules =="
"$PY" -I -c "import vllm.v1.attention.backends.alu_attn" 2>/dev/null && ok "alu_attn backend module" || bad "alu_attn backend module"
"$PY" -I -c "import vllm.model_executor.kernels.linear.mixed_precision.rdna2_w4a16" 2>/dev/null && ok "rdna2_w416 W4A16 dispatch" || bad "rdna2_w4a16 dispatch"
"$PY" -I -c "from vllm.triton_utils.force_first_config import r2o_autotune; assert callable(r2o_autotune)" 2>/dev/null && ok "scoped Triton configuration interface" || bad "scoped Triton configuration interface"

echo "== 4. alu_attn package (full optimizations dependency) =="
if [[ $CORE_ONLY == 1 ]]; then
  echo "  INFO  explicit core-only verification; ALU not qualified"
else
"$PY" -I - <<'PY'
from vllm.v1.attention.backends.alu_policy import disabled_reason, load_native
import torch

reason = disabled_reason()
if reason:
    print(f"  INFO  {reason}; native ALU attention not requested")
    raise SystemExit(3)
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
alu_rc=$?
case "$alu_rc" in
  0) ok "ALU native attention ABI and visible GPU architecture" ;;
  3) echo "  INFO  ALU disabled by policy (not a native qualification)" ;;
  *) bad "ALU full-profile gate unavailable (automatic attention selection may fall back)" ;;
esac
fi

echo "== 5. gfx1030 environment switches =="
if "$PY" -I - <<'PY'
from vllm import envs

required = {
    "VLLM_ROCM_GFX1030_" + suffix for suffix in (
        "CUSTOM_AR", "QUICK_REDUCE", "QUICK_REDUCE_SO", "GPTQ_GRAPH",
        "WIDE_UA", "SPLITKV", "WVSPLITK", "WVSPLITK_EXT",
        "WVSPLITK_EXT_MAX", "WVSPLITK_SINGLE", "WVSPLITK_SINGLE_MAX",
        "WVSPLITK_CHUNK", "GDN_STATIC_WINNERS", "GDN_ALU", "GDN_PREFILL_ALU",
    )
} | {
    "VLLM_ROCM_USE_SKINNY_GEMM", "VLLM_TRITON_FORCE_FIRST_CONFIG",
    "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION",
    "VLLM_ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16",
    "VLLM_RDNA2_PREFILL_DEBUG", "ALU_DISABLE", "ALU_PLATFORM_COMPAT_ONLY",
    "ALU_DISABLE_BACKEND", "ALU_DISABLE_QUICK_REDUCE",
    "ALU_DISABLE_GDN_DECODE", "ALU_DISABLE_GDN_PREFILL",
    "ALU_DISPATCH_DEBUG", "ALU_GEMM_DEBUG",
}
missing = required.difference(envs.environment_variables)
if missing:
    raise SystemExit("Missing R2O startup settings: " + ", ".join(sorted(missing)))
names = sorted(
    name for name in envs.environment_variables
    if name.startswith(("VLLM_ROCM_GFX1030_", "VLLM_ROCM_QUICK_REDUCE_"))
    or name in (
        "VLLM_ROCM_USE_SKINNY_GEMM", "VLLM_TRITON_FORCE_FIRST_CONFIG",
        "VLLM_RDNA2_PREFILL_DEBUG", "ALU_DISABLE", "ALU_PLATFORM_COMPAT_ONLY",
        "ALU_DISABLE_BACKEND", "ALU_DISABLE_QUICK_REDUCE",
        "ALU_DISABLE_GDN_DECODE", "ALU_DISABLE_GDN_PREFILL",
        "ALU_DISPATCH_DEBUG", "ALU_GEMM_DEBUG",
    )
)
for name in names:
    value = getattr(envs, name)
    print(f"  {name}={value!r} ({'explicit' if envs.is_set(name) else 'default'})")
if envs.VLLM_TRITON_FORCE_FIRST_CONFIG:
    from vllm.triton_utils.force_first_config import _supported_triton
    print("  R2O Triton build recognized:", _supported_triton(),
          "(request only; device, kernel and capture eligibility still apply)")
PY
then
  ok "R2O startup settings parsed"
else
  bad "invalid R2O startup setting"
fi

echo "== 6. GPU visibility =="
GC=$("$PY" -I -c "import torch;print(torch.cuda.device_count())" 2>/dev/null || echo 0)
if [ "${GC:-0}" -gt 0 ]; then
  ok "$GC GPU(s) visible; archs: $("$PY" -I -c "import torch;print({torch.cuda.get_device_properties(i).gcnArchName for i in range(torch.cuda.device_count())})" 2>/dev/null)"
else
  bad "no GPUs visible (build-only environment? serving requires gfx1030)"
fi

echo "== 7. requested QuickReduce native interface =="
if "$PY" -I - <<'PY'
import torch
from vllm import envs
from vllm.distributed.device_communicators.quick_all_reduce import (
    _check_native_api, _load_gfx1030_external_qr,
)
from vllm.distributed.device_communicators.quick_reduce_policy import ROCM_PROFILE

def report(native):
    print(f"  QR ABI {native.qr_abi_version()}: {native.qr_profile()}")
    print(f"  native byte capacity: {native.qr_max_size()}")

arches = {
    torch.cuda.get_device_properties(i).gcnArchName.split(":", 1)[0]
    for i in range(torch.cuda.device_count())
}
regime = envs.VLLM_ROCM_QUICK_REDUCE_QUANTIZATION
checked = False
if envs.VLLM_ROCM_GFX1030_QUICK_REDUCE:
    reason = envs.r2o_alu_disabled_reason("QUICK_REDUCE")
    if reason:
        print(f"  INFO  gfx1030 QuickReduce disabled by {reason}")
    elif "gfx1030" not in arches:
        print("  INFO  gfx1030 QuickReduce requested but no gfx1030 device visible")
    elif regime != "FP":
        raise SystemExit("gfx1030 QuickReduce requires VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=FP")
    else:
        report(_load_gfx1030_external_qr())
        checked = True
if regime != "NONE" and arches.intersection(("gfx942", "gfx950")):
    if envs.VLLM_BATCH_INVARIANT:
        print("  INFO  CDNA QuickReduce disabled by batch-invariant mode")
    else:
        from vllm import _custom_ops as native
        _check_native_api(native, ROCM_PROFILE)
        report(native)
        checked = True
if not checked:
    print("  INFO  no eligible requested QuickReduce profile; RCCL fallback")
PY
then
  ok "QuickReduce policy and requested applicable ABI checks (not group qualification)"
else
  bad "requested QuickReduce configuration or binary is incompatible; serving will use RCCL"
fi

echo
echo "RESULT: $pass pass / $fail fail"
echo "Runtime qualification is separate: check actual selected layer backends and"
echo "native kernel traces, differential outputs, graph replay and performance."
echo "A capability report, import or native ABI match alone does not prove execution."
[ "$fail" -eq 0 ]
