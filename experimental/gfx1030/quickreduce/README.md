# RDNA2 quick-reduce (experimental)

Fast two-shot all-reduce for gfx1030 tensor parallelism. Enabled at runtime with:
`VLLM_ROCM_GFX1030_QUICK_REDUCE=1` + `VLLM_ROCM_GFX1030_QUICK_REDUCE_SO=<path to .so>`.

- `src/` — the CUDA/HIP sources (custom_quickreduce, quickreduce lib, pybind wrapper).
- `build.sh` — compiles `qr_gfx1030_vllm031.so` from `src/` (needs your ROCm venv).

Build it once: `VENV=/path/to/venv bash build.sh`. This tree ships source only (no prebuilt .so).
