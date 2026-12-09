#!/usr/bin/env bash
# Build the RDNA2 quick-reduce collective .so from source (see build_qr.py).
# Requires a ROCm venv with the vLLM build stack (provides torch + wheel-SDK).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${VENV:?set VENV=/path/to/your/venv}"
cd "$HERE"
rm -rf build dist *.egg-info
MAX_JOBS="${MAX_JOBS:-8}" PYTORCH_ROCM_ARCH=gfx1030 \
    "$VENV/bin/python" build_qr.py build_ext --inplace
"$VENV/bin/python" - <<'PY'
import importlib.util
import shutil
import sysconfig
from pathlib import Path

name = "qr_gfx1030_vllm031"
source = Path(name + sysconfig.get_config_var("EXT_SUFFIX")).resolve()
spec = importlib.util.spec_from_file_location(name, source)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Cannot load built QuickReduce module: {source}")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
from vllm.distributed.device_communicators.quick_reduce_policy import QR_REQUIRED_APIS
if not all(callable(getattr(module, method, None)) for method in QR_REQUIRED_APIS):
    raise RuntimeError("Built QuickReduce module is missing ABI 1 methods")
abi, profile, capacity = module.qr_abi_version(), module.qr_profile(), module.qr_max_size()
if (type(abi) is not int or abi != 1 or profile != "gfx1030-fp16-fp-v1"
        or type(capacity) is not int or capacity != 327680):
    raise RuntimeError("Built QuickReduce module has the wrong ABI, profile or capacity")
shutil.copyfile(source, name + ".so")
PY
echo "built: $HERE/qr_gfx1030_vllm031.so"
