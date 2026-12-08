# R2O numerical correctness and precision — Correction 3

## Changes and contracts

- Native RDNA2 GPTQ promotes the original FP16 scale directly to FP32, including
  the high-nibble scale/16 calculation. For example, a normal FP16 scale
  2^-14 + 2^-24 must not turn a weight equal to the zero point into a nonzero
  value through subnormal scale/16 rounding. Dequantized dot operands remain
  FP16; dot accumulation, cross-split accumulation and final rounding follow
  the FP32 -> FP16 contract. FP16-dequantized weights and the final FP16 result
  can still overflow if their mathematical values exceed representable range.
- Split-K partials use FP32 output scratch, with direct stores for one split
  and FP32 atomic adds otherwise, followed by a single FP16 conversion. Tile
  geometry, the split selection algorithm and the FP16 dot2 ISA are retained.
  Atomic order is not bitwise deterministic for arbitrary floating-point inputs.
  FP32 scratch consumes additional VRAM and the final cast adds a launch;
  measure throughput rather than assuming the historical packed CAS performance.
  Static prefill variants no longer request duplicate dynamic LDS.
- Gemma fused residual-add computes the variance and normalized output from the
  same unrounded FP32 residual sum; only saved residual and final output are
  rounded to FP16, matching the IR native contract. The R2O wave32 kernel is
  selected only on gfx1030 with supported FP16 tensors; BF16, FP32, other
  architectures and batch-invariant execution retain the standard IR path.
- Wide unified attention masks spare GQA lanes at each query-block boundary.
  Split-KV uses the ordinary strided V-cache layout for a single split, excludes
  incompatible cache layouts/dtypes and noncausal routing, masks page-table
  tail loads, and excludes zero-token and multi-token rows from decode-only
  processing. ALU single-paged-prefill rejects a cache/table that cannot cover
  the requested sequence instead of silently truncating it.
- ALU GDN prefill accepts only its supported dense single-sequence layout.
  Packed sequence boundaries must be respected on every call, not checked once
  and assumed forever. Packed inputs use boundary-aware Triton; this may reduce
  performance of previously opted-in ALU packed-prefill runs. ALU GDN decode
  requires its actual FP16 IO, FP32 state, head dimensions and supported layout.
  Do not catch a failed native state-mutating launch and retry it.
- External gfx1030 QuickReduce is restricted to uncompressed FP16 (FP);
  BF16 and compressed modes are not admitted until qualified. Existing FP16
  serving configuration already selects FP. Correction 5 subsequently adds
  group agreement, native ABI and directed peer-atomic gates to both gfx1030
  and built-in ROCm QR, and routes captured collectives to RCCL. See
  [QuickReduce compatibility](R2O_QUICKREDUCE.md); a numerical check alone
  does not establish transport safety.

## Regression commands

Rebuild and install from the exact corrected source in the intended ROCm
environment. Enable the documented gfx1030 wave32 build flag, verify that
Python loads the newly built extension, and record commit, wheel hash, GPU,
ROCm, PyTorch, Triton and companion version/hash. Use absolute test paths
from a directory where the checkout cannot shadow the installed extension.

```bash
python -m pytest -q tests/rocm/test_r2o_native_validation.py \
  tests/rocm/test_r2o_graph_ownership.py \
  tests/rocm/test_r2o_gemm_numerics.py

R2O_TEST_ALU=1 python -m pytest -q \
  tests/rocm/test_r2o_attention_numerics.py \
  tests/rocm/test_r2o_gdn_numerics.py
```

The tests explicitly exercise native operators, randomized nonuniform packed
weights and zero points, GPTQv1/v2, partial tiles, irregular dimensions,
scale rounding, cancellation and overflow, FP16/BF16 skinny GEMM, residual
state precision, GQA, physical page permutation, NaN-filled KV tails, short
and 16K-plus context, fresh/cached/verification attention routes, and multi-step
GDN recurrent state. The companion flag is required for ALU-specific cases;
missing requested companion symbols fail rather than count as a pass.

For collective tests, first independently qualify peer access **and peer
atomics**, including actual VM/bare-metal isolation and XGMI topology.
A fully connected topology or a positive peer-access flag alone is insufficient.
Use only an isolated, previously qualified local XGMI clique with no active
inference jobs. Do not enable these tests on unsupported PCIe or VM mappings.
Use the exact rebuilt R2O ABI 1 QuickReduce module selected for qualification:

```bash
# Set the actual installed module path, then run on a qualified clique.
export VLLM_ROCM_GFX1030_QUICK_REDUCE_SO=/absolute/path/to/qualified_module.so
R2O_TEST_COLLECTIVES=1 R2O_TEST_TP=2 python -m pytest -q \
  tests/rocm/test_r2o_collective_numerics.py
# Repeat the gfx1030 QR numerical cases with R2O_TEST_TP=4; QR TP8 is excluded.
```

The collective tests compare actual native custom/quick reduction on each rank
against RCCL and a separately calculated FP64 sum. Native dispatch rejection,
unexpected fallback, hung or failed workers, modified inputs, nonfinite outputs
and numerical mismatches are failures. The subprocess deadline bounds the test
controller, not recovery of a GPU after a driver-level hang. Stop and diagnose
any fault; do not repeatedly retry unsafe topology.
The legacy custom-AR case is a standalone qualification test; Correction 5
withholds legacy custom-AR/AITER IPC routes from ROCm serving. The separate
LLM missing-module regression uses TP2 to match its test model's head geometry.

## Acceptance criteria

The test-local tolerances are proposed release gates, not measured error
claims. GPTQ and FP16 GEMM use independent FP64 references and atol/rtol 0.003;
the cancellation counterexamples require exact results. BF16 GEMM uses
0.012, FP16 attention 0.003 and BF16 attention 0.015. Gemma uses
atol 0.002/rtol 0.001 and exact saved residuals. GDN checks both output and
state (state tolerance 0.0005 absolute / 0.003 relative for recurrent decode).
Collective tests use 0.005 for FP16 and 0.032 for BF16 against FP64 and also
compare RCCL. All finite reference outputs must remain finite. Do not loosen
a tolerance to obtain a pass without explaining the numerical error and its
model-level effect.

For W6800X and V620, run the full matrix including graph ownership tests,
native versus alternate kernel route traces, eager versus graph-replayed
logits, long-context 16K/240K where feasible, mixed prefill/decode, TP1/2/4
where supported, and MTP verification. Include multiple seeds, variable
batch sizes, model-level logits/perplexity and deterministic known-answer
smoke tests. Record per-case maximum absolute/relative error, failures/skips,
latency, TTFT, tokens/s, peak VRAM, and comparison against the previously
qualified configuration. Measure performance separately from the reference
tests (which intentionally synchronize/copy).

On a compatible gfx90a/MI250 or other stock architecture, verify that the
R2O-specific numerical dispatch restrictions preserve normal noncollective
backend selection. Correction 5 separately changes ROCm collective routing:
legacy custom-AR/AITER IPC is withheld, and architectures outside the supported
QR profiles use RCCL. Collective qualification on a non-peer-atomic system
must verify safe RCCL fallback, not force a native collective.

The CPU arithmetic counterexamples establish why the three precision formulas
needed correction. They do not constitute a native build or a GPU test.
No hardware qualification or performance equivalence is claimed by this
source change alone. All failures, missing requested capabilities and
unexplained skipped required cases block public release.
