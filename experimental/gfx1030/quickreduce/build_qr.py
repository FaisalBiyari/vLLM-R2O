#!/usr/bin/env python3
"""Build qr_gfx1030_vllm031.so from source.

Uses torch.utils.cpp_extension (CUDAExtension), which on ROCm hipifies the
.cu -> .hip automatically and resolves the CUDA shim headers. This is the
same mechanism that compiles vLLMs _rocm_C and the ALU Attention kernels,
and is proven on the ROCm 10 wheel-SDK stack. A raw hipcc/clang invocation
does not work there (missing cublas_v2.h shim); do not "simplify" this to
a manual compiler line.

Run:  VENV=/path/to/venv bash build.sh
"""
import os
import setuptools
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

HERE = os.path.dirname(os.path.abspath(__file__))
ext = CUDAExtension(
    name="qr_gfx1030_vllm031",
    sources=[os.path.join(HERE, "src/qr_wrapper.cpp"),
             os.path.join(HERE, "src/custom_quickreduce.cu")],
    include_dirs=[os.path.join(HERE, "src"), os.path.join(HERE, "src/quickreduce")],
    extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3", "-std=c++20"]},
    define_macros=[("WITH_ROCM", "1"), ("USE_ROCM", "1"),
                   ("VLLM_TARGET_DEVICE", "rocm"),
                   ("TORCH_EXTENSION_NAME", "qr_gfx1030_vllm031")],
)
setuptools.setup(
    name="qr_gfx1030_vllm031",
    ext_modules=[ext],
    cmdclass={"build_ext": BuildExtension},
)
