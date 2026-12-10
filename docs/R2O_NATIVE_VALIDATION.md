# R2O native validation — Correction 1

The gfx1030 native validation changes defend raw C++/HIP entry points, including calls that bypass Python dispatch. They preserve the optimized kernel implementations; unsupported inputs must fail before launch.

## Native contracts

- RDNA2 GPTQ decode and prefill: FP16 activation and scales; int32 packed weights and zeros; same HIP device; 2D tensors; contiguous packed weights/zeros/scales; 16-byte-aligned packed weight. Shapes are A [M,K], weight [K/8,N], zeros [groups,N/8], scales [groups,N]. K must be positive and divisible by 32, N positive and divisible by 8, and groups positive and divide K with group size divisible by 32. Empty activation rows return an empty output without a kernel launch. Noncontiguous activation is materialized; prefill also realigns offset activation views when needed.
- The native GPTQv1 route does not support nonempty act-order indices. The Python selection path already excludes desc_act checkpoints; the raw native op now rejects nonempty g_idx rather than dereferencing unvalidated GPU indices. Rank-local unsupported quantization groups and partial native extension builds are excluded during Python selection.
- GPTQ native dispatch checks the runtime-reported gfx1030 architecture, including intentional HSA architecture overrides. It rejects other architectures rather than launching an empty device stub.
- Prefill split-K must divide K in whole K_STEP tiles and fit the LDS budget. Debug overrides must parse as integers, use supported config IDs, and satisfy the same split checks. Existing automatic selection and valid tuning overrides remain available.
- Native Gemma RMSNorm requires matching devices, dimensions and FP16 contiguous tensors, finite nonnegative epsilon, nonempty hidden size and nonoverlapping writable buffers. Empty batches are no-ops. The fused kernel uses one mutable input/output pointer to avoid violating restrict alias assumptions.
- Wave32 wvSplitK validates same-device operands, matching K, supported batch size, positive CU count, index limits, aligned vector loads and the backing storage size of padded rows on gfx1030. Other architectures retain their upstream layout handling. Valid padded views remain supported when their entire row padding is backed by storage.
- Immediate HIP launch errors are checked without adding device synchronization. Asynchronous GPU faults still require execution/synchronization in qualification tests.

## Qualification

From a clean checkout of the corrected commit, rebuild and install the native extension using the documented gfx1030 ROCm build procedure, with `VLLM_ROCM_GFX1030_WVSPLITK=1` at build time. Use an activated environment with the newly built extension, not an older wheel. Ensure the source checkout does not shadow the installed extension. Record the source SHA, GPU model and architecture, Python/PyTorch/ROCm/Triton versions, native build log and the test output.

Run:
```bash
python -m pytest -q tests/rocm/test_r2o_native_validation.py
```

The tests call native ops directly, check malformed inputs (including zero groups, mismatched shapes, strides, dtype, devices, alignment and debug overrides), and verify simple valid results and empty batches. On a gfx1030 host, missing native operators are failures, not skips. Cross-device tests need at least two GPUs. A non-ROCm or non-gfx1030 environment cannot qualify these kernels.

Required release evidence: clean native build and passing suite on W6800X, including two-device tests, and repeat on V620 if that optional device family is in the owner-approved release scope; run the relevant inherited ROCm skinny-GEMM regression suite and repeat the existing production GPTQ/FP16 serving benchmarks. Preserve throughput and correctness evidence against the previous qualified configuration.

## Scope boundary

This correction addresses tensor validation and immediate launch checks. Correction 2 subsequently replaces the process-wide persistent GPTQ buffer mechanism with independent allocator-owned outputs; see [R2O_GRAPH_SAFETY.md](R2O_GRAPH_SAFETY.md). Concurrent invocations, graph replay, memory retention and asynchronous error recovery still require the hardware qualification described there. These checks are not a substitute for differential numerical validation, sanitizer testing, hardware/topology qualification or full model serving tests. No hardware execution is claimed by source review alone.
