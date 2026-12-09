# R2O Triton configuration selection — Correction 8

This contract describes current source. It does not qualify the historical
wheels or performance results.

## Scope and precedence

The old process-wide replacement of `Autotuner.run` is retired. Only six
explicitly annotated functions in `vllm/third_party/flash_linear_attention/ops`
can use the R2O selector. All other kernels (including external libraries) use
unmodified Triton autotuning.

| First-config request | Static-winner request | Eligible kernel behavior |
| --- | --- | --- |
| 0 | 0 or 1 | Stock autotuning |
| 1 | 0 | First compile/load-valid candidate in declared order |
| 1 | 1 | Unique exact historical winner first, then declared order |

Both flags still default off in direct vLLM and on in the tuned serve.sh
profile. A static-winner request alone does not activate the selector.
Batch-invariant mode vetoes both. Set flags before importing vLLM and use
consistent settings on all ranks. No global Triton settings are rewritten.

The effective owning/launch device must report gfx1030 through ROCm and
Triton's active HIP target. All tensor arguments must belong to that device.
Unsupported architectures, unavailable runtime, unsupported argument types,
unrecognized Triton distributions, custom tuning/compile/load hooks,
reset/restore semantics, pruning or performance models retain stock behavior.
This path does not initialize HIP at import time.

The private compile/load and JIT-cache interfaces were reviewed against
[ROCm/triton 669b31ac](https://github.com/ROCm/triton/tree/669b31ac).
The recognized distributions are 3.8.0 with that git prefix and the
rocm10.0.0 or rocm10.1.0 local build suffix. A bare 3.8.0 or unrelated
build is deliberately not accepted merely because the version number matches.
Re-review the actual APIs before admitting another build. This version gate
is not a substitute for verifying the wheel hash or provenance.

## Six historical GDN configuration requests

| Module | Kernel | Config kwargs | Warps | Stages |
| --- | --- | --- | ---: | ---: |
| cumsum | chunk_local_cumsum_scalar_kernel | {} | 1 | 3 |
| chunk_scaled_dot_kkt | chunk_scaled_dot_kkt_fwd_kernel | BK=32 | 4 | 4 |
| solve_tril | merge_16x16_to_64x64_inverse_kernel | {} | 2 | 4 |
| wy_fast | recompute_w_u_fwd_kernel | {} | 8 | 2 |
| chunk_delta_h | chunk_gated_delta_rule_fwd_kernel_h_blockdim64 | BV=32 | 4 | 2 |
| chunk_o | chunk_fwd_kernel_o | BK=32, BV=64 | 8 | 2 |

Match by exact module/function identity and complete configuration, not list
index or kernel name alone. Only existing configs with num_ctas=1, no
maxnreg/IR override and no custom config hook are eligible. An absent or
ambiguous winner (for example a runtime-dependent candidate list) preserves
the declared first-config order; the selector never inserts a new config.
Compile/load validity is not numerical or performance qualification.

## Selection and capture safety

On an eager miss, compile with the real launch arguments using Triton's
warmup-only path. Resolve the compiled launch handle to check resource limits
without invoking it. Only compile-time assertion and out-of-resource
rejections can advance to another candidate. Unexpected compiler errors
propagate. If every candidate fails preflight, raise an explicit error before
any real launch. Do not silently benchmark the rejected candidates.

After selection, submit exactly one real launch. Propagate all launch errors
without retry or fallback. Never use an error after submission as evidence
that another kernel may safely write the same buffers.

Each annotated autotuner owns a bounded, 128-entry LRU selection cache and
lock. No global object-id cache or tensor references are retained. Cache
identity includes the visible launch ordinal, target and warp size,
debug/instrumentation settings, positional/named scalar values, tensor
dtype/shape/strides/alignment, concrete grid, complete candidate signatures
and static-winner policy. Callable grids remain the known pure host geometry
functions of these six kernels; the real JIT performs its own binding and
launch. Changing a tensor address without changing its alignment does not
require a new selection. Different argument representations may conservatively
produce separate entries.

Process identity changes discard the inherited selection cache and lock.
This does not make inherited initialized HIP contexts safe: use the normal
supported worker lifecycle and do not fork a GPU-initialized parent. The
lock protects selection and host launch state, not synchronization or
ownership of caller tensors.

A selected route may run during graph capture only if its selection was
warmed eagerly and the pinned Triton JIT cache contains the exact loaded
specialization for that device. A cold or evicted selection, or a missing
compiled handle, is a named error before compilation or launch in capture.
Warm the needed signatures before capture, or disable first-config at startup.
Unmodified upstream routes retain their own capture requirements.

## Tests and release qualification

From a full checkout, the CPU policy suite does not require Triton or ROCm:

```bash
python -m pytest --noconftest -q tests/test_force_first_config.py
```

The isolated CPU execution on byte-identical copies of the selector and
test file passed 29 tests. The one checkout-wide annotation test was
deselected in that isolated environment; verify it in the full checkout.

On each qualified gfx1030 host (W6800X/Duo and V620) using the rebuilt R2O
environment and the pinned AMD Triton wheel:

```bash
R2O_TEST_TRITON_SELECTION=1 VLLM_TRITON_FORCE_FIRST_CONFIG=1 \
  VLLM_ROCM_GFX1030_GDN_PREFILL_ALU=0 \
  python -m pytest -v -s tests/rocm/test_r2o_triton_selection_gpu.py
```

This explicit qualification request fails if the device or build is
unsupported, or if any of the six optimized routes is not exercised.
It compares FP16/BF16, dense/packed GDN outputs and final state against
stock and an FP64 recurrence, reports actual selected configs, and checks
warm cumsum graph replay. Also run the existing GDN recurrence and native
regression suites with first-config on and off.

Before release, record the actual selected configuration of every kernel
and any missing/invalid historical winner, run repeated concurrent and
multi-device workloads, check graph replay and numerical drift, and
benchmark the old global policy against the scoped policy and stock.
The broader historical skip-autotune effect is intentionally no longer
promised for unaudited kernels; measure its startup and throughput impact.
Verify non-gfx1030 (including gfx90a/MI250) and non-ROCm isolation and
confirm no R2O selector is used. Actual GPU execution, performance,
current-wheel qualification, and dedicated CI remain outstanding release
gates.
