# R2O upstream performance and native audit — 2026-12-10

Research only. No upstream merge, new dependency approval, GPU qualification,
or claimed R2O speedup. Keep the reviewed CPython 3.12 / ROCm 10.1
environment and the exact source base `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`
(upstream release-branch commit dated 2026-11-14) for the qualification
cycle. Evaluate further optimizations after the clean baseline.

## Current upstream evidence

- [vLLM v0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0)
  (2026-12-08) includes ROCm 10.1, AITER 0.1.30.post2 and Python 3.14
  release images. The stack change is not an in-place compatible update
  of the frozen CPython 3.12 R2O dependency graph.
- [Triton v3.9.0](https://github.com/triton-lang/triton/releases/tag/v3.9.0)
  (2026-10-27) includes AMD-specific compiler, HIP runtime and cache fixes.
  It is a separate compiler investigation, not a replacement for the two
  AMD Triton 3.8.0 vendor artifacts currently being compared.
- [RCCL release records](https://github.com/ROCm/rccl/releases) are not
  sufficient to identify the RCCL binary in a ROCm 10.1 TheRock wheel.
  Inspect the actually loaded library, digest, runtime version and peer
  topology; do not infer it from an unrelated public ROCm release tag.

## Prioritized review candidates

| Candidate / evidence | gfx1030 (RDNA2) | gfx90a (MI250) | Qualification boundary |
|---|---|---|---|
| [vLLM #66320](https://github.com/vllm-project/vllm/pull/66320), Qwen3.5 AMD model | High: Triton norm/RoPE/gate and GDN norm fusion concepts | High: same fusion concepts | Merged Nov 16; upstream validation on gfx950/gfx942. Isolate the portable kernels, verify operation order, state updates, dtype, and eager/graph numerical agreement. Do not enable AITER custom collectives. |
| [vLLM #63483](https://github.com/vllm-project/vllm/pull/63483), pure-TP dual-batch overlap | Later, only if a qualified multi-device route is available | High: test compute/RCCL overlap across 2/4/8 dies | Merged Nov 14 after pinned base timestamp; MRV2 dependency and high-priority comm stream. Upstream needed hipBLASLt warmup to avoid GPU hang. Require group-agreed collective sequence and graph/stream lifetime tests; not a simple cherry-pick. |
| [vLLM #64145](https://github.com/vllm-project/vllm/pull/64145), async scheduling depth | Conditional on CPU/launch bottleneck | Conditional on CPU/launch bottleneck | Merged Nov 19. MRV2 only. Compare depth 2/3/4 at equal workload; measure host pinned memory, cancellations and speculative acceptance, not just token/s. |
| [vLLM #67104](https://github.com/vllm-project/vllm/pull/67104), avoid unused MTP post-attention rows | Consider for Qwen MTP verification | Same | GLM specialized path, not automatically applicable. Prove no removed row affects KV, recurrent state, logits, sampling or later verification. |
| [vLLM #53131](https://github.com/vllm-project/vllm/pull/53131), widen pointer offsets | High correctness priority | High correctness priority | Merged Nov 21. Audit shared HIP-compiled norm, quant and routing kernels for multiply-before-cast; reproduce safe boundary arithmetic in host tests and GPU-reference tests. This review does not assert a complete port. |
| [vLLM #63383](https://github.com/vllm-project/vllm/pull/63383), ROCM_RDNA_ATTN | Design reference: GQA packing, split-KV, packed cache and fallback | Design reference only | Actual backend is gfx1151 and uses WMMA. Do not widen its architecture predicate or copy WMMA instructions to RDNA2/CDNA2. |
| [vLLM #62536](https://github.com/vllm-project/vllm/pull/62536), ROCm 10.1 | Audit AMD SMI discovery, loader and runtime provenance | Same; also inspect runtime signalling changes | Merged Nov 27. Compare ROCR and AITER version-specific changes independently. Do not patch the host runtime or accept new packages automatically. |
| [vLLM #69442](https://github.com/vllm-project/vllm/pull/69442), AITER update | Reference only | Reference only | Merged Dec 4; upstream required changes to fallback/precision tests. No automatic enablement of newer GPU kernels. |

Use the official PR links, review the merge diffs against the exact pinned
base and local modifications before preparing a patch. Some older ideas
may already have equivalent code in the release branch; the inventory is
not a claim that every change is absent.

## Compiler-specific work

Triton 3.9.0 upstream release notes identify TheRock SDK discovery and
loaded-HIP mismatch checks (#11028, #11398, #11492), external-library
cache invalidation (#11884), RDNA barrier correctness (#10906), and HIP
parallel module loading deadlock fixes (see AMD/HIP section of release
notes). Check these against the actual AMD compiler build provenance and
cache keys. Earlier compiler notes also list CDNA1/2 direct-to-LDS
restrictions (#8280), large-tensor pointer canonicalization (#8359),
gfx9 wave-ID codegen (#8601), and small-K MFMA selection (#8278).
These are checks against the vendor fork, not assertions about which
patches are present in either wheel.

First compare the original frozen compiler pair on the same approved
environment. Only then consider a separately built 3.9 research arm with
a reviewed AMD LLVM revision, TheRock SDK identity and exact compiler
artifact hash. In every arm verify code-object target, numerical
correctness, compile success, cache isolation and warm/cold timings.
Do not use HSA architecture spoofing as a substitute for a supported
instruction set.

Explicit exclusions: gfx950/gfx942-only monokernels, native FP8/MXFP4
instructions, gfx1151 WMMA attention, gfx11/gfx12-only dot instructions,
and gfx1250 tensor data movement are not qualified on gfx1030 or gfx90a.
The reported MI300/MI355 and NVIDIA speedups are not predictions for R2O.

## Native audit changes and remaining boundaries

- CU and architecture resolution now share the tensor-owning ordinal.
  Vector-load alignment checks precede affected skinny GEMM dispatch.
  LLMM1 validates shape, K/row tiles, address extent and device limits;
  inactive lanes no longer read uninitialized values.
- gfx950 reduction-counting GEMM requires the actual gfx950 device,
  valid shapes, alignment, and known non-capturing stream state. Eager
  pool construction publishes only fully initialized allocations.
  Graph capture uses the remaining eligible backend path until
  graph-owned workspace lifetime is validated. This does not enable
  gfx950 code on the baseline targets.
- Torch RCCL fallback combines normalization and the independent
  output allocation into one contiguous clone. The PyNccl normalization,
  QR eligibility and failure handling remain unchanged. No duplicate
  submission or retry is introduced.
- Still open: LLMM1 half2/bfloat162 intermediate products and accumulation
  need adversarial FP64 comparisons for overflow/cancellation; upstream
  shared kernels and all int32 arithmetic require further targeted
  review. AMD SMI cache-capacity discovery currently consults the first
  handle; map PCI/UUID to owning device before claiming mixed-device
  cache tuning. Eager stream-pool lifetime and reuse on stream teardown,
  asynchronous launch failure, concurrent streams, and overlapping graph
  executions need physical tests. Do not generalize the host checks into
  a guarantee of native memory or graph safety.

## Qualification order after hardware becomes available

1. Establish exact approved wheelhouse and native ABI on gfx1030 and
   separately on gfx90a; verify source and loaded runtime identities.
2. Run numerical/architecture and collective qualification gates,
   including offset views, noncontiguous layouts, invalid shapes,
   repeated capture/replay, and all participating ranks.
3. Profile prefill and decode separately using rocprofv3 / HIP traces;
   record kernel time, occupancy, memory and collective bytes, p50/p95
   TTFT and TPOT, throughput and peak memory. Retain raw results and
   exact config. No extrapolated performance figures.
4. Test one isolated candidate at a time; retain baseline when numerical
   correctness, reliability or the previously defined acceptance gates
   fail. Do not bundle compiler, model runner, communication or dependency
   changes into one comparison.

See [prequalification research](R2O_PREQUALIFICATION_RESEARCH.md) and
[final qualification](R2O_FINAL_QUALIFICATION.md).
