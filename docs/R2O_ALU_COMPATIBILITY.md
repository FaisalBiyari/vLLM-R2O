# R2O ALU attention compatibility — Correction 4

## Companion contract

The in-tree backend is the single R2O attention integration. It does not
import the companion native extension at module import time. At selection it
requires a loadable ROCm companion with exact DECODE_ABI_VERSION=3,
ATTENTION_INTEGRATION_ABI=1, callable fwd_varlen and dec, and advertised
specializations covering the R2O head/GQA set. A newer ABI is not assumed
compatible. The current ALU source interface was inspected at
`616bafd8a9607a221dd8088f2767ef6e2ca9fd6c`; that is source inspection,
not verification of a wheel built from it. Rebuild and verify the exact
companion binary; the historical 0.13.1 release asset has not been qualified.

The supported precision for managed attention is FP16 or FP32 with matching
actual query/KV cache dtype. The current ALU native paged decode rejects
BF16, including when its bounded eager BF16 forward diagnostic is enabled.
BF16 models retain an eligible host backend. No silent BF16-to-FP16 cast.

Selection requires ROCm gfx1030, supported head size (16,32,48,64,80,96,
112,128,160,192,224,256,512), rank-local GQA (1,2,3,4,6,8), equal K/V head
dimensions, and a supported power-of-two page size (16 through 65536).
These are admitted source contracts, not claims that every cross-product has
been benchmarked. The actual query device architecture is checked at forward
time, preserving intentional runtime-reported HSA architecture overrides.
A force setting does not waive the ABI, runtime architecture or precision
checks. ALU_DISABLE, ALU_DISABLE_BACKEND and ALU_PLATFORM_COMPAT_ONLY
take precedence; use startup environment settings and restart after changes. Correction 7 centralizes these vetoes, also applies them to the respective external GDN and gfx1030 QR routes, and retains the companion's Boolean compatibility convention. See [environment policy](R2O_ENVIRONMENT_POLICY.md).

## Selection and fallback

ALU advertises only its actual integration features, not all of Triton's.
Reject sinks, ALiBi, chunk lookback, multimodal prefixes, R-SWA, noncausal,
encoder/cross-attention, MLA/sparse, quantized KV/prequantized queries,
batch invariance, KV connectors, PCP/DCP and adaptive verification with
CPU/device length mismatch. Normal causal sliding-window attention stays
eligible through the paged route. Fused output quantization is not advertised.

Rank-local layer information participates in the selection cache key; two
layers with the same head dimension but different GQA/cache dtype cannot
reuse an incompatible selection. Unknown geometry is ineligible.
The built-in ROCm platform and the known ALU platform plugin use the
same in-tree selector for attention. Other platform/communicator behavior
is not replaced. Explicit stock and foreign registered CUSTOM selections
remain honored; an ALU-owned CUSTOM alias resolves to explicit ALU_ATTN.
Use ALU_ATTN for an explicit ALU request.

Automatic selection skips incompatible ALU and tries the normal eligible ROCm
backends. Explicit ALU_ATTN rejection is an actionable startup error, even in
packed-KV runs. After allocation, invalid invocation contracts are errors,
not permission to reinterpret a cache or switch backends during graph
capture. Native launch errors propagate: never retry a partially executed
native operation on another backend.

## Execution and graph contract

FRESH and single-request cached prefill (SPP) require reliable CPU scheduler
facts: actual prefill rows, nonempty monotone query intervals, exact packed
token count, and compatible sequence bounds. The SPP route is FP16-only.
Missing or uncertain host facts, mixed batches, shared-cache layers without
dense K/V, sliding windows and graph capture use device-metadata paged
attention (DEC). The gather must cover the whole sequence; no silent
truncation. CPU metadata cannot prove the current length of an asynchronous
verification row, so adaptive verification is excluded.

Pre-launch checks cover same-device tensors, precision, head geometry,
cache shape/strides/alignment, int32 metadata shapes, page-table capacity,
output shape and storage aliasing. GPU-resident page IDs, cumulative offsets
and live lengths still rely on the trusted scheduler contract. This is not a
validator for arbitrary untrusted GPU metadata. No GPU .item() is introduced.

Graph capture uses only the paged route, retains the runner's dummy device
lengths, and does not capture a CPU-derived FRESH/SPP branch. Graph support
is conservatively UNIFORM_BATCH (single-token decode and uniform
multi-token verification), not full mixed/prefill capture. Multi-step draft
metadata refresh support is not advertised until separately qualified.
ALU_DISPATCH_DEBUG reports attempted FRESH/SPP/DEC calls, not successful
kernel completion or graph-replay counts.

## Regression and release evidence

Use the exact corrected R2O build and a compatible source-built ALU
companion in the same ROCm environment. Verify imports are from installed
packages rather than checkout shadows.

```bash
python -m pytest -q tests/rocm/test_r2o_alu_policy.py \
  tests/rocm/test_r2o_alu_selection.py

R2O_TEST_ALU=1 python -m pytest -q tests/rocm/test_r2o_attention_numerics.py \
  tests/rocm/test_r2o_gdn_numerics.py

bash verify-r2o.sh
```

The policy suite can be run without a real companion or GPU using mocked
native imports and device facts. Selection tests exercise the real selector
with mocked candidate enumeration and native availability. GPU tests cover
FP16/FP32 native forward routes against independent dense references,
shared cache, sliding window/softcap, padded rows, malformed input rejection,
native error propagation and replay with changed live context lengths.

Qualification must also compare automatic vs explicit TRITON_ATTN on
unsupported configurations, confirm forced ALU failures are clear, exercise
missing/old companions, and trace actual native engagement in a clean
FP16 production serve. Test W6800X and V620, TP1/2/4 as appropriate,
different GQA/head sizes (including 512), 1024-token pages, mixed batches,
MTP verification, 16K and longer contexts, eager/graph logits and latency.
Verify BF16 and non-gfx1030 models retain correct stock attention. Record
versions, binary hashes, test failures/skips, model logits, TTFT, decode
throughput, tail latency and peak VRAM. The previous release benchmarks
do not qualify this changed selection, graph policy or companion binary.
