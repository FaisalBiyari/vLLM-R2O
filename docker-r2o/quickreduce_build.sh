#!/usr/bin/env bash
# Build the RDNA2 quick-reduce collective .so from source.
#
# TWO translation units, TWO compilers (compiling the wrapper alone fails to
# link: "undefined symbol: qr_destroy" — the kernels live in the HIP TU):
#   1. src/custom_quickreduce.hip  — the __global__ kernel TU (includes
#                                    quickreduce/quick_reduce_hip.h).
#                                    Compiled with `hipcc -c` (COMPILE ONLY —
#                                    a full hipcc run fails at its host-link
#                                    step, which cannot see torch's libs).
#   2. src/qr_wrapper.cpp          — pybind11 glue; host C++ via torch
#                                    cpp_extension, with the HIP object linked
#                                    in via extra_ldflags (passing a .o in
#                                    `sources` is NOT supported by ninja build).
#
# Everything is resolved from VENV (torch + _rocm_sdk_devel), so the .so
# matches the running server's ABI exactly.
#
# Env:
#   VENV        ROCm PyTorch venv (required)
#   QR_SRC_ROOT quickreduce source root (default: <repo>/experimental/gfx1030/quickreduce)
#   QR_OUT      where to write the .so (default: QR_SRC_ROOT)
#
# Output: $QR_OUT/qr_gfx1030_vllm031.so. In the Docker build the runtime stage
# COPYs it from /opt/quickreduce/.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${VENV:?set VENV=/path/to/your/venv (ROCm PyTorch venv)}"
QR_SRC_ROOT="${QR_SRC_ROOT:-$HERE/../experimental/gfx1030/quickreduce}"
QR_OUT="${QR_OUT:-$QR_SRC_ROOT}"
SRC="$QR_SRC_ROOT/src"
[ -f "$SRC/qr_wrapper.cpp" ] || { echo "ERROR: missing $SRC/qr_wrapper.cpp" >&2; exit 2; }
[ -f "$SRC/custom_quickreduce.hip" ] || { echo "ERROR: missing $SRC/custom_quickreduce.hip" >&2; exit 2; }
mkdir -p "$QR_OUT"

"$VENV/bin/python" - "$VENV" "$SRC" "$QR_OUT" <<'PY'
import os, sys, shutil, subprocess
from pathlib import Path
import torch

venv, src, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
if torch.version.hip is None:
    sys.exit("ERROR: QuickReduce requires ROCm PyTorch")
site = str(Path(torch.__file__).resolve().parent.parent)
torch_inc = str(Path(torch.__file__).resolve().parent / "include")
# Resolve the ROCm compiler root. Prefer the venv's _rocm_sdk_devel (exact ABI
# match for THIS venv's torch). Fall back to the base image's /opt/rocm — the
# torch[device-gfx1030] wheel bundles only _rocm_sdk_core (runtime libs), NOT
# _rocm_sdk_devel (the compiler), so in a clean Docker build /opt/rocm from the
# rocm/dev base is the compiler; it is the same ROCm 10.0.0 torch is built
# against, so the device code is ABI-compatible.
_rocm_devel = os.path.join(site, "_rocm_sdk_devel")
if os.path.isfile(os.path.join(_rocm_devel, "bin", "hipcc")):
    rocm = _rocm_devel
elif os.path.isfile("/opt/rocm/bin/hipcc"):
    rocm = "/opt/rocm"
else:
    sys.exit("ERROR: no hipcc found (tried _rocm_sdk_devel and /opt/rocm)")
hipcc = os.path.join(rocm, "bin", "hipcc")
os.environ["ROCM_HOME"] = rocm
os.environ["PYTORCH_ROCM_ARCH"] = "gfx1030"
from torch.utils.cpp_extension import load

build_dir = os.path.join(src, "build")
os.makedirs(build_dir, exist_ok=True)
obj_hip = os.path.join(build_dir, "custom_quickreduce.o")
common = ["-c", "-std=c++20", "-O3", "-fPIC", "-fvisibility=hidden",
          "--offload-arch=gfx1030",
          f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
          "-DWITH_ROCM", "-DUSE_ROCM", "-DVLLM_TARGET_DEVICE=rocm", "-D__HIP_PLATFORM_AMD__=1",
          f"-I{src}", f"-I{src}/quickreduce",
          f"-I{torch_inc}", f"-I{torch_inc}/torch/csrc/api/include", f"-I{rocm}/include"]

print(f"hipcc -c {src}/custom_quickreduce.hip (kernels) ...", flush=True)
subprocess.run([hipcc, *common,
                f"{src}/custom_quickreduce.hip", "-o", obj_hip], check=True)

print(f"cpp_ext {src}/qr_wrapper.cpp (pybind glue) + link {obj_hip} ...", flush=True)
module = load(
    name="qr_gfx1030_vllm031",
    sources=[src + "/qr_wrapper.cpp"],
    extra_include_paths=[src, src + "/quickreduce"],
    extra_cflags=["-std=c++20", "-O3", "-fvisibility=hidden"],
    extra_ldflags=[obj_hip],
    is_python_module=True,
    with_cuda=True,
    verbose=True,
    build_directory=build_dir,
)
out = os.path.join(out_dir, "qr_gfx1030_vllm031.so")
if module.qr_abi_version() != 1 or module.qr_profile() != "gfx1030-fp16-fp-v1":
    sys.exit("ERROR: built QuickReduce module has the wrong ABI or profile")
required = ("qr_device_identity", "qr_peer_access", "qr_quiesce", "qr_close_peers")
if not all(callable(getattr(module, method, None)) for method in required):
    sys.exit("ERROR: built QuickReduce module is missing ABI 1 methods")
shutil.copyfile(module.__file__, out)
print("built:", out)
PY
echo "quickreduce .so ready: $QR_OUT/qr_gfx1030_vllm031.so"
