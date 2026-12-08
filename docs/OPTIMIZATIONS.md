# R2O Optimization Catalog (complete set, carried from 0.11.1 → 0.12.0)

Every optimization R2O has ever shipped, where it lives, how to turn it on,
and how to PROVE it engaged. Serve-script defaults below = the full set the
lab runs in production.

## Hardware support matrix

| Hardware | Status |
|---|---|
| Radeon Pro V620 / W6800X / W6900X, RX 6800 / 6800 XT / 6900 XT / 6900 XTX (**gfx1030 / Navi 21**) | ✅ **supported** — full optimization set |
| Other AMD RDNA2 (gfx1032/1034: RX 6600/6700) | ⚠️ kernels are gfx1030-tuned; expect partial/no engagement |
| RDNA3/4, CDNA, NVIDIA, Intel, CPU | ➡️ builds and runs as stock vLLM; R2O paths do not engage (by design) |

Verified in-lab: 4× W6800X (XGMI TP4) and 4× V620 (TP4). Reference model: Qwen3.8-27B (fp16 + GPTQ-4bit).

**V620 topology note:** V620 cards behind a PLX switch **without atomic peer routing** (e.g. the x3130 topology) cannot use the custom collectives — launch with
`VLLM_ROCM_GFX1030_QUICK_REDUCE=0 VLLM_ROCM_GFX1030_CUSTOM_AR=0` (plain RCCL; all other optimizations unaffected).

## The switch set (env vars — all 8, exactly the 0.11.1 production list)

| # | Switch | What it does | Lives in |
|---|---|---|---|
| 1 | `VLLM_ROCM_GFX1030_WVSPLITK=1` | wave32 split-K skinny GEMM decode path (+ `skinny_gemms_wvsplitk*.cu`; build-time flag too) | this tree (`csrc/rocm/`) |
| 2 | `VLLM_ROCM_USE_SKINNY_GEMM=1` | skinny GEMM family enable | this tree |
| 3 | `VLLM_ROCM_GFX1030_WIDE_UA=1` | wide unified-attention tuning for RDNA2 (`triton_unified_attention`) | this tree |
| 4 | `VLLM_ROCM_GFX1030_SPLITKV=1` | split-KV decode | this tree |
| 5 | `VLLM_ROCM_GFX1030_CUSTOM_AR=1` | custom all-reduce for gfx1030 TP | this tree + vLLM 0.34 `--enable-custom-all-reduce` |
| 6 | `VLLM_ROCM_GFX1030_QUICK_REDUCE=1` | quick-reduce TP collective (`qr_gfx1030_vllm034.so`) | **alu_attn wheel** (router + .so) |
| 7 | `VLLM_TRITON_FORCE_FIRST_CONFIG=1` | deterministic Triton config (kills autotune variance) | this tree |
| 8 | `VLLM_ROCM_GFX1030_GDN_STATIC_WINNERS=1` | GDN/Mamba static kernel winners (Qwen3.8 hybrid) | this tree dispatch + **alu_attn** GDN kernels |

## Kernels & backends shipped in-tree (beyond the switches)

- **RDNA2 GPTQ W4A16**: `csrc/rocm/q_gemm_rdna2*.cu`, `qdq_4_rdna2.cuh` + `vllm/model_executor/kernels/linear/mixed_precision/rdna2_w4a16.py` — native 4-bit decode + prefill
- **Gemma fused layer-norm**: `csrc/rocm/layernorm_gemma.cu`
- **Independent native GPTQ output ownership**: `csrc/rocm/rdna2_graph_keepalive.cuh` (ABI 2). The historical keepalive slots are retired. Managed graph serving with native GPTQ is experimental and requires `VLLM_ROCM_GFX1030_GPTQ_GRAPH=1`; otherwise graph-enabled configurations use another eligible backend. See [graph safety](R2O_GRAPH_SAFETY.md).
- **GDN ops tuning**: `chunk_delta_h.py`, `chunked_prefill_paged_decode.py` (+615-line SPP/DEC path)
- **ALU_ATTN attention backend**: R2O's in-tree integration is eligible automatically for compatible gfx1030 layers. Unsupported features, BF16 paged attention and incompatible native ABIs are excluded before selection. See [ALU compatibility](R2O_ALU_COMPATIBILITY.md).
- **Vendored `triton_kernels`**: `vllm/third_party/triton_kernels/` (build never reaches out to git)
- **MTP speculative decoding**: `serve.sh MTP=K` (`MTP=0` off) — works with the full set above
- **quick-reduce sources + provenance**: `experimental/gfx1030/quickreduce/`

The eight switches above describe the original production profile. Native GPTQ graph eligibility remains a separate, default-off qualification gate. Current main also uses FP32 split-K accumulation, corrected attention addressing, boundary-aware Triton for packed GDN prefill and uncompressed FP16-only gfx1030 QuickReduce. See [numerical validation](R2O_NUMERICAL_VALIDATION.md); the historical measurements have not yet qualified these corrections.

## Getting the `alu_attn` companion wheel

The historical companion asset was published on this repository's Releases page
(cp312, ROCm 10.1). Current main requires the explicit ABI checks described
in [ALU compatibility](R2O_ALU_COMPATIBILITY.md); rebuild and qualify a
compatible companion instead of assuming the old asset is suitable.

## Proof of engagement (do this — don't trust boot lines)

1. **Build gate**: `bash verify-r2o.sh` → nm symbols (`wvSplitK`, `gptq_gemm_rdna2`, `rdna2_graph_output_abi`, `gemma_rms_norm`)
2. **Runtime gate**: verify selected layer backends, actual native kernel names in a trace, and QR router eligibility on each rank. A capability report or `ALU_DISPATCH_DEBUG=1` attempted-route count alone does not prove execution or correctness.
3. **Correctness gate**: temp=0 known-answer probe (e.g. `17*23` → `391`) — throughput numbers on garbage output mean nothing
4. Lab reference (2026-12-05, 4× W6800X XGMI, fp16, MTP:2): **51.5 t/s @ 1K**, 240K+ context decode OK, tool-calling OK

## Non-gfx1030 behavior

All R2O CUDA/HIP kernels are `__gfx1030__`-guarded and the plugin claims only
gfx1030 → on any other device everything degrades gracefully to stock vLLM.
Building on a non-gfx1030 machine works (cross-compile `PYTORCH_ROCM_ARCH=gfx1030`),
serving there gets you plain vLLM behavior.
