# R2O persistent buffers and graph capture safety — Correction 2

## Findings and replacement

The previous implementation returned views into process-wide static capture
and eager slots for both native GPTQ kernels. A later invocation could overwrite
a still-live earlier result, including across streams, host threads and devices.
It also retained every retired allocation indefinitely and could let eager
operations write into frozen capture storage. Global capture/freeze flags were
not tied to an actual graph and could be left in the wrong state on errors.

The new native output ABI (version 2) allocates and zero-initializes an
independently owned PyTorch tensor for every native GPTQ call. Correction 2
preserved the original kernel arithmetic; Correction 3 subsequently changes
split-K accumulation to FP32 with one final FP16 cast while retaining the tile
geometry and selection. See [numerical validation](R2O_NUMERICAL_VALIDATION.md).
PyTorch's allocator can recycle storage after its legitimate lifetime, while
live tensors retain ownership. During capture PyTorch allocates from the
appropriate graph-private pool. There are no static output tensors, unbounded
keepalive vectors, raw immortal allocations, global capture flags or explicit
device synchronization in this allocation path.

The old exported capture/freeze functions are deprecated compatibility no-ops;
the actual runner and graph manager no longer call them or suppress errors from
them. This also removes the overlapping capture/freeze protocol during profiling,
nested captures and graph release. The normal upstream graph lifecycle remains
in charge. This change is scoped to the native RDNA2 GPTQ outputs; it does not
certify unrelated upstream or ALU graph integrations.

Normal PyTorch stream ordering applies: use stream waits and record_stream
where necessary when passing tensors between streams. A single graph's static
inputs and outputs must not be used concurrently by separate requests. Graphs
that share a pool must obey PyTorch's capture/replay ordering requirements.
Independent graph pools can be tested for simultaneous replay. Graph-owned
output addresses remain valid for replay, but replay updates their values;
clone results if they must survive a subsequent replay.

## Managed serving policy

A historical gfx1030 mixed-prefill/FULL-decode replay corruption motivated the
old workaround. Independent outputs fix its unsafe ownership contract but have
not yet been demonstrated to resolve that historical hardware failure. Therefore
managed native GPTQ graph serving is **experimental** until qualification:

- Default: the RDNA2 W4A16 backend requires an explicit graph-disabled vLLM
  configuration (or enforce_eager). If graphs are enabled or configuration is
  unknown, the native backend is ineligible and normal selection tries other
  eligible mixed-precision backends. A forced native selection without opt-in
  fails rather than silently using the unsafe historical protocol.
- `VLLM_ROCM_GFX1030_GPTQ_GRAPH=1` (also accepts `true`) permits native GPTQ
  with graphs for controlled qualification. Invalid/other values do not enable
  the opt-in. This is not a switch to restore the old persistent buffers.
- `--enforce-eager` on the vLLM CLI allows native GPTQ without graph capture,
  subject to ordinary shape, dtype and architecture eligibility.
- The existing FP16, ALU attention, skinny-GEMM and collective optimization
  switches are not globally disabled by this policy.
- Raw native operators are intentionally available for low-level capture tests;
  the managed eligibility policy is not a guarantee for an external caller.
- Install/verify and native kernel selection check output ABI 2, preventing
  an old extension from being accepted as the corrected native GPTQ backend.

The new allocation may change GPU memory usage and throughput. Do not infer
performance parity from the previous release measurements.

## Qualification procedure

Build and install the exact corrected commit from a clean checkout in an
activated gfx1030 ROCm environment (enable WVSPLITK at build time as documented).
Ensure the tested extension is the new build, not a cached or old release wheel.
Run from a directory where the repository source does not shadow the installed
extension; use absolute paths to tests if necessary.

```bash
python -c 'import torch, vllm._rocm_C; assert torch.ops._rocm_C.rdna2_graph_output_abi() == 2'
python -m pytest -q tests/rocm/test_r2o_native_validation.py
python -m pytest -q tests/rocm/test_r2o_graph_ownership.py
```

Run on W6800X and V620, with two or more visible gfx1030 GPUs for the
cross-device tests. Record skips, failures, native build logs, device/driver
and ROCm/PyTorch versions, source SHA and test output. Hardware tests cover
both native GEMMs: simultaneous live outputs, cross-device use, concurrent
host threads and streams, repeated allocation reclamation, separate/shared
graph pools, mixed eager work between replays, graph release and recapture,
capture exception recovery and deprecated-hook isolation.

For end-to-end qualification, compare the same exact GPTQ checkpoint and
settings on both hosts:

1. Native GPTQ eager baseline; verify the native path actually engaged.
2. Graph-enabled default, without opt-in; verify alternate eligible kernel
   selection or a clear failure for explicitly forced RDNA2.
3. Native GPTQ with graph opt-in, using FULL_DECODE_ONLY and PIECEWISE where
   supported; verify the native decode and prefill kernel names in a trace.
4. Repeat mixed 16K prefill / short decode at concurrency 1, 2 and 4, then
   supported longer-context workloads, MTP verification and graph recapture
   after profiling. Compare outputs/logits against the eager baseline with
   suitable numerical tolerances, not just generated text.
5. Run a sustained mixed workload and repeated create/release cycles. Record
   allocated and reserved VRAM, peak memory, GPU errors, request failures,
   TTFT, decode throughput and p95/p99 latencies. Verify no monotonic live
   allocation growth or cross-request corruption.
6. Re-run the FP16 reference workload to ensure the GPTQ-specific changes
   did not regress the unrelated optimized serving configuration.

Keep the native graph opt-in default off until this evidence is reviewed.
A failed capture, numerical mismatch, GPU fault, memory growth or significant
performance regression blocks qualification. Do not re-enable immortal shared
buffers to recover a throughput result. If allocator behavior still fails,
investigate a graph-owned, bounded workaround and qualify it separately.
