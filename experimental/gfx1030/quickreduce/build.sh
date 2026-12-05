#!/usr/bin/env bash
# Build the RDNA2 quick-reduce collective .so from source (see build_qr.py).
# Requires a ROCm venv with the vLLM build stack (provides torch + wheel-SDK).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${VENV:?set VENV=/path/to/your/venv}"
cd "$HERE"
rm -rf build dist *.egg-info
source "$VENV/bin/activate"
MAX_JOBS="${MAX_JOBS:-8}" python build_qr.py build_ext --inplace
cp -f qr_gfx1030_vllm031.cpython-313-x86_64-linux-gnu.so qr_gfx1030_vllm031.so
echo "built: $HERE/qr_gfx1030_vllm031.so"
