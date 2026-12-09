# R2O Optimization Catalog (complete set, carried from 0.11.1 → 0.12.0)

The historical optimization set, its implementation and its current eligibility
gates. Serve-script requests do not override the compatibility and qualification
checks described below.

## Hardware support matrix

| Hardware | Status |
|---|---|
| Radeon Pro V620 / W6800X / W6900X, RX 6800 / 6800 XT / 6900 XT / 6900 XTX (**gfx1030 / Navi 21**) | Target family, not an approved compatibility list; each product, corrected component and collective topology requires qualification |
| Other AMD RDNA2 (gfx1032/1034: RX 6600/6700) | ⚠️ kernels are gfx1030-tuned; expect partial/no engagement |
| RDNA3/4, CDNA, NVIDIA, Intel, CPU | gfx1030-specific paths remain off; built-in ROCm QR also follows Correction 5 |

Historical lab configurations: 4× W6800X (XGMI TP4) and 4× V620 (TP4).
Reference model: Qwen3.8-27B (fp16 + GPTQ-4bit). These observations do not
qualify the corrected source, native ABI or transport policy.

**V620 topology note:** V620 cards behind a PLX switch **without atomic peer routing** (e.g. the x3130 topology) cannot use the custom collectives — launch with
`VLLM_ROCM_GFX1030_QUICK_REDUCE=0 VLLM_ROCM_GFX1030_CUSTOM_AR=0` (plain RCCL; all other optimizations unaffected).
Correction 5 enforces directed native-atomic and topology eligibility at startup
even when QR is requested, and withholds legacy custom-AR/AITER IPC routes
throughout ROCm serving.

## The switch set (env vars — all 8, exactly the 0.11.1 production list)

| # | Switch | What it does | Lives in |
|---|---|---|---|
| 1 | `VLLM_ROCM_GFX1030_WVSPLITK=1` | wave32 split-K skinny GEMM decode path (+ `skinny_gemms_wvsplitk*.cu`; build-time flag too) | this tree (`csrc/rocm/`) |
| 2 | `VLLM_ROCM_USE_SKINNY_GEMM=1` | skinny GEMM family enable | this tree |
| 3 | `VLLM_ROCM_GFX1030_WIDE_UA=1` | wide unified-attention tuning for RDNA2 (`triton_unified_attention`) | this tree |
| 4 | `VLLM_ROCM_GFX1030_SPLITKV=1` | split-KV decode | this tree |
| 5 | `VLLM_ROCM_GFX1030_CUSTOM_AR=1` | historical gfx1030 custom AR request; withheld from serving by Correction 5 | RCCL fallback pending separate qualification |
| 6 | `VLLM_ROCM_GFX1030_QUICK_REDUCE=1` | qualified eager FP16 TP2/TP4 QuickReduce, up to 327680 bytes | in-tree router + rebuilt R2O ABI 1 module; see [QuickReduce](R2O_QUICKREDUCE.md) |
| 7 | `VLLM_TRITON_FORCE_FIRST_CONFIG=1` | scoped first-valid compile/load selection for six gfx1030 GDN kernels | this tree |
| 8 | `VLLM_ROCM_GFX1030_GDN_STATIC_WINNERS=1` | prefer unique exact historical GDN configurations (requires first-config) | this tree; see [Triton selection](R2O_TRITON_SELECTION.md) |

## Kernels & backends shipped in-tree (beyond the switches)

- **RDNA2 GPTQ W4A16**: `csrc/rocm/q_gemm_rdna2*.cu`, `qdq_4_rdna2.cuh` + `vllm/model_executor/kernels/linear/mixed_precision/rdna2_w4a16.py` — native 4-bit decode + prefill
- **Gemma fused layer-norm**: `csrc/rocm/layernorm_gemma.cu`
- **Independent native GPTQ output ownership**: `csrc/rocm/rdna2_graph_keepalive.cuh` (ABI 2). The historical keepalive slots are retired. Managed graph serving with native GPTQ is experimental and requires `VLLM_ROCM_GFX1030_GPTQ_GRAPH=1`; otherwise graph-enabled configurations use another eligible backend. See [graph safety](R2O_GRAPH_SAFETY.md).
- **GDN ops tuning**: `chunk_delta_h.py`, `chunked_prefill_paged_decode.py` (+615-line SPP/DEC path)
- **ALU_ATTN attention backend**: R2O's in-tree integration is eligible automatically for compatible gfx1030 layers. Unsupported features, BF16 paged attention and incompatible native ABIs are excluded before selection. See [ALU compatibility](R2O_ALU_COMPATIBILITY.md).
- **Vendored `triton_kernels`**: `vllm/third_party/triton_kernels/` (build never reaches out to git)
- **MTP speculative decoding**: `serve.sh MTP=K` (`MTP=0` off) — works with the full set above
- **quick-reduce sources + provenance**: `experimental/gfx1030/quickreduce/`

The eight switches above describe the original production profile, not the current default requests. Correction 7 keeps six compute defaults on in the reference preset; QR and legacy custom AR default off, with no implicit external QR library. See [environment policy](R2O_ENVIRONMENT_POLICY.md) for direct-runtime defaults, precedence and typed values. Native GPTQ graph eligibility remains a separate, default-off qualification gate. Current main also uses FP32 split-K accumulation, corrected attention addressing, boundary-aware Triton for packed GDN prefill and uncompressed FP16-only gfx1030 QuickReduce. See [numerical validation](R2O_NUMERICAL_VALIDATION.md); the historical measurements have not yet qualified these corrections.

Correction 5 adds unanimous startup policy and binary agreement, directed peer
access/native-atomic checks, explicit selected-device ownership and coordinated
IPC teardown. ROCm serving withholds legacy CustomAllreduce and AITER IPC
routes, including on CDNA; QR's peer checks do not certify their independent
protocols. Rejected groups use RCCL. Both built-in ROCm and ALU platform
selection use the in-tree policy.
QR graph capture is withheld in favor of RCCL, including the built-in CDNA QR
profile. See [QuickReduce compatibility and qualification](R2O_QUICKREDUCE.md)
for supported architectures, fallback behavior and the pending hardware gates.

## Getting the `alu_attn` companion wheel

The historical companion asset was published on this repository's Releases page
(cp312, ROCm 10.1). Current main requires the explicit ABI checks described
in [ALU compatibility](R2O_ALU_COMPATIBILITY.md); rebuild and qualify a
compatible companion instead of assuming the old asset is suitable.
QuickReduce has a separate R2O ABI 1 contract; a standalone ALU lifecycle ABI
does not satisfy it. Rebuild QR from the corrected R2O source and qualify its
exact binary before enabling the native collective.

## Proof of engagement (do this — don't trust boot lines)

1. **Build gate**: `bash verify-r2o.sh` → nm symbols (`wvSplitK`, `gptq_gemm_rdna2`, `rdna2_graph_output_abi`, `gemma_rms_norm`) and the requested QuickReduce native ABI/profile. An import check does not qualify a physical collective.
2. **Runtime gate**: verify selected layer backends, actual native kernel names in a trace, and QR router eligibility on each rank. A capability report or `ALU_DISPATCH_DEBUG=1` attempted-route count alone does not prove execution or correctness.
3. **Correctness gate**: temp=0 known-answer probe (e.g. `17*23` → `391`) — throughput numbers on garbage output mean nothing
4. Lab reference (2026-12-05, 4× W6800X XGMI, fp16, MTP:2): **51.5 t/s @ 1K**, 240K+ context decode OK, tool-calling OK

## Non-gfx1030 behavior

The gfx1030-specific native paths remain architecture-scoped. Correction 5
also tightens the built-in QuickReduce contract on supported `gfx942`/`gfx950`
devices, withholds legacy ROCm custom-AR/AITER IPC and uses RCCL during capture.
Other architectures are not admitted to QuickReduce by a substring match or
by examining a different GPU's properties.
Cross-compilation with `PYTORCH_ROCM_ARCH=gfx1030` does not establish runtime
compatibility; serving still checks each selected device and native component.

Correction 6 also removes the serving/image default HSA override and the
affected process-wide first-device architecture caches. An explicitly supplied
`HSA_OVERRIDE_GFX_VERSION` remains effective through ROCm's runtime report.
Backend selection and native dispatch use the selected/current or owning
tensor device. A multi-target binary's operator registration alone does not
establish device compatibility. See [hardware detection](R2O_HARDWARE_DETECTION.md)
for visibility handling, override examples and the pending hardware matrix.


Current candidate qualification and the explicitly scoped physical test matrix
are defined in [the final execution plan](R2O_FINAL_QUALIFICATION.md). No
historical benchmark or target-family listing constitutes current support.
