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
if module.qr_abi_version() != 1 or module.qr_profile() != "gfx1030-fp16-fp-v1":
    raise RuntimeError("Built QuickReduce module has the wrong ABI or profile")
required = ("qr_device_identity", "qr_peer_access", "qr_quiesce", "qr_close_peers")
if not all(callable(getattr(module, method, None)) for method in required):
    raise RuntimeError("Built QuickReduce module is missing ABI 1 methods")
shutil.copyfile(source, name + ".so")
PY
echo "built: $HERE/qr_gfx1030_vllm031.so"
