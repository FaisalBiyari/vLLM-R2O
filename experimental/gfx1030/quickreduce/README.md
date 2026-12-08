# RDNA2 quick-reduce (experimental)

This directory builds the external gfx1030 profile of R2O QuickReduce. It
requires R2O native ABI 1 and profile `gfx1030-fp16-fp-v1`. The eligible
configuration is eager FP16, uncompressed FP, TP2 or TP4, and positive payloads
divisible by 16 bytes up to 327680 bytes. Every rank must pass the shared
configuration, binary, device, one-hop XGMI and directed native-atomic checks.
An enable setting requests those checks; it does not override them.

## Build from a complete checkout

The sources under `src/` include the canonical implementation in
`csrc/rocm/quickreduce/`. Copying this experimental directory alone is
insufficient. Build from a complete checkout of the corrected R2O source
using the ROCm/PyTorch environment that will load the module:

```bash
# Run from the repository root with the intended ROCm environment activated.
VENV=/absolute/path/to/rocm/venv bash experimental/gfx1030/quickreduce/build.sh
```

`build.sh` targets gfx1030, derives the Python extension suffix and PyTorch
C++ ABI from that interpreter, checks the resulting ABI/profile, and writes
`experimental/gfx1030/quickreduce/qr_gfx1030_vllm031.so`. The historical module
basename is retained; the native interface and profile checks determine
compatibility. This tree ships source only.

After native and hardware qualification, use the absolute output path:

```bash
export VLLM_ROCM_GFX1030_QUICK_REDUCE=1
export VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=FP
export VLLM_ROCM_GFX1030_QUICK_REDUCE_SO=/absolute/path/to/vLLM-R2O/experimental/gfx1030/quickreduce/qr_gfx1030_vllm031.so
bash verify-r2o.sh
```

An old R2O binary or standalone ALU QuickReduce module is not compatible merely
because it has the same filename. Rebuild and qualify the exact current source.
The verification script checks the requested import/interface, not collective
correctness or physical peer support. Rejected groups use RCCL consistently;
graph capture and its outer warmup also use RCCL. Native execution failures
require the worker group to stop rather than retry through another transport.

See [QuickReduce compatibility, lifecycle and qualification](../../../docs/R2O_QUICKREDUCE.md)
for the complete contract, shutdown rules and regression commands.
