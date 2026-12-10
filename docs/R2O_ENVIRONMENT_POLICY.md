# Environment variable policy — Correction 7

This policy describes current source, not a qualification of historical wheels.
Set runtime flags before importing vLLM or starting the worker group. Restart
after changes; environment caching and import-time native discovery are
intentionally startup-scoped. Use the same settings across TP ranks.

## Parsing and precedence

R2O-owned Boolean settings use a shared Python parser and equivalent native,
CMake and launch-only Bash parsing where needed. ASCII whitespace is ignored
at the ends and case does not matter. True: `1`, `true`, `yes`, `on`.
False: `0`, `false`, `no`, `off`, and the explicit empty string.
An unset setting alone receives its declared default. Unrecognized R2O Boolean
values (including arbitrary nonzero integers) produce a named error rather than
silently enabling an optimization. This does not redefine unrelated upstream,
PyTorch, ROCm or third-party environment-variable grammars.

ALU-owned controls retain the companion's convention: any nonempty value
other than the recognized false values is true after trimming and case
normalization. This deliberately preserves compatibility and ensures that
even an unrecognized nonempty disable value cannot accidentally activate an
ALU component. Use documented 1/0 values for clarity.

For R2O's external ALU attention, gfx1030 QR and GDN integrations, the veto
order is ALU_DISABLE, ALU_PLATFORM_COMPAT_ONLY, ALU_DISABLE_<component>,
then VLLM_BATCH_INVARIANT. Components are BACKEND, QUICK_REDUCE,
GDN_DECODE and GDN_PREFILL. Component disables are independent. ALU_FORCE
and ALU_FORCE_<component> remain available to the companion but cannot
override the R2O vetoes, an explicit R2O route opt-out, or any native ABI,
tensor precision, architecture, graph or topology qualification gate.
ALU-specific disables do not blanket-disable independently owned host kernels.
Explicit HSA overrides are preserved; they are not evidence of compatibility.

## Defaults

The table distinguishes an ordinary direct vLLM launch from the tuned
canonical serve.sh preset (before any companion/plugin changes). The preset
supplies defaults only for unset variables and does not equate an empty
Boolean with an unset one. The six compute requests are retained; the
two historical collective requests now default off.

| Setting | Direct runtime | serve.sh |
| --- | --- | --- |
| VLLM_ROCM_USE_SKINNY_GEMM | 1 | 1 |
| VLLM_ROCM_GFX1030_WVSPLITK | 0 | 1 |
| VLLM_ROCM_GFX1030_WIDE_UA | 0 | 1 |
| VLLM_ROCM_GFX1030_SPLITKV | 0 | 1 |
| VLLM_TRITON_FORCE_FIRST_CONFIG | 0 | 1 |
| VLLM_ROCM_GFX1030_GDN_STATIC_WINNERS | 0 | 1 |
| VLLM_ROCM_GFX1030_CUSTOM_AR | 0 | 0 (legacy route withheld) |
| VLLM_ROCM_GFX1030_QUICK_REDUCE | 0 | 0 |
| VLLM_ROCM_QUICK_REDUCE_QUANTIZATION | NONE | NONE |
| VLLM_ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16 | 1 | 0 |
| VLLM_ROCM_GFX1030_QUICK_REDUCE_SO | unset | unset |
| VLLM_ROCM_GFX1030_GPTQ_GRAPH | 0 | 0 |
| VLLM_ROCM_GFX1030_GDN_ALU | 0 | 0 |
| VLLM_ROCM_GFX1030_GDN_PREFILL_ALU | 0 | 0 |
| VLLM_ROCM_GFX1030_WVSPLITK_EXT / _SINGLE | 1 | 1 |
| VLLM_RDNA2_PREFILL_DEBUG | 0 | 0 |
| ALU_DISPATCH_DEBUG / ALU_GEMM_DEBUG | 0 | 0 |

Static GDN winner selection requires the first-config mechanism, a
gfx1030 launch device and the recognized AMD Triton build. Correction 8
limits the mechanism to six explicitly annotated kernels; all other kernels
retain stock autotuning. Batch-invariant mode vetoes the selector. See
[Triton selection](R2O_TRITON_SELECTION.md) for cache, fallback and capture
requirements. The GDN decode selector is a mode, not an unrestricted
integer or a Boolean: 0 disables it, 1 requests the existing v2 route, and
2 requests v4. Textual Boolean aliases select modes 0 or 1. The GDN
prefill request does not permit unsupported packed layouts. The native
GPTQ graph request remains an independent experimental opt-in.

The wvSplitK limits are decimal integers, validated against the native
row-count contract. Invalid or empty numeric settings are rejected:
`VLLM_ROCM_GFX1030_WVSPLITK_EXT_MAX` 5–25 (default 25),
`VLLM_ROCM_GFX1030_WVSPLITK_SINGLE_MAX` 5–25 (default 23), and
`VLLM_ROCM_GFX1030_WVSPLITK_CHUNK` 2–25 (default 12).
Quantization is a separate enumerated setting; NONE is not an enable
request. Only FP (uncompressed FP16) is eligible for external gfx1030 QR.
The gfx1030 profile never casts BF16 to FP16.

## Build versus runtime

VLLM_ROCM_GFX1030_WVSPLITK has separate build-time and runtime effects.
CMake defaults off when this build request is unset. The full installer
intentionally enables compilation for its build command only; the installer's
build request does not export a runtime choice into subsequent commands.
Runtime requests cannot create code objects or waive native guards.

## Serving

The canonical profile retains the reference model settings, TP4, FP16,
MTP default 0 and FULL_DECODE_ONLY graph mode, but all six compute flags
and other exposed tuning settings can be overridden. MODEL must be supplied.
VENV defaults to the installer's r2o-venv directory; there is no host-specific
fallback. LOG is an optional exclusive new log path; the default is a
private unique log in the per-port state directory. R2O_CACHE_ROOT sets the common cache
directory (default under XDG_CACHE_HOME or ~/.cache), with explicit
VLLM_CACHE_ROOT, TORCHINDUCTOR_CACHE_DIR and TRITON_CACHE_DIR taking precedence.
Existing operator allocator, tunable-op and HSA settings are preserved.
GU remains the preset's selected-device list; other GPU visibility masks
are cleared in that preset. The launcher continues to isolate Python and
ROCm library resolution and fixes VLLM_SKIP_P2P_CHECK=0.

NOYARN, R2O_ALLOW_REMOTE and R2O_TRUST_REMOTE_CODE use the Boolean grammar
above. MTP in serve.sh is a nonnegative decimal integer.
R2O_SERVED_NAME, R2O_BLOCK_SIZE, R2O_MAX_NUM_SEQS,
R2O_MAX_NUM_BATCHED_TOKENS and R2O_COMPILE_CONFIG provide reference-preset
overrides; they do not imply arbitrary combinations are qualified.
Correction 9 retires the legacy Docker build recipe; Correction 10 also
retires its entrypoint. Historical scripts/ launch names delegate to the
canonical managed launcher (MTP takes precedence over MTP_K).
Network/process policy is specified in [serving security](R2O_SERVING_SECURITY.md).
That policy deliberately fixes the Python HTTP frontend, internal loopback
addresses, private RPC directory, safe development/LoRA/debug settings and
explicit TLS/authentication requirements; these are not compute tuning knobs.
Ordinary direct vLLM launches do not inherit the managed-launcher policy.

Example: disable specific compute requests while retaining the other defaults.

```bash
MODEL=/path/to/model VLLM_ROCM_GFX1030_WIDE_UA=off \
  VLLM_TRITON_FORCE_FIRST_CONFIG=0 bash serve.sh
```

Example: request QR only with a trusted, rebuilt, qualified R2O ABI 1 binary
and an eligible FP16 TP2/TP4 XGMI group. All rank, peer-atomic, tensor and ABI
checks still apply; captured collectives use RCCL.

```bash
VLLM_ROCM_GFX1030_QUICK_REDUCE=1 \
  VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=FP \
  VLLM_ROCM_GFX1030_QUICK_REDUCE_SO=/absolute/path/to/qualified_r2o_qr.so \
  MODEL=/path/to/model bash serve.sh
```

Do not substitute an old companion library based on its filename. An
ineligible group retains RCCL; legacy custom AR remains withheld.

## Verification

`verify-r2o.sh` requires the startup-setting registry, prints parsed values
and whether each is explicit or defaulted, and distinguishes disabled native
routes from requested ABI checks. Run it in the same environment as the
intended launch; it does not simulate defaults injected by serve.sh.
Neither an environment value nor an import/ABI check proves actual kernel
engagement. Use native traces, numerical comparison and serving benchmarks
on the target hardware.

CPU tests:

```bash
python -m pytest -q tests/rocm/test_r2o_environment_policy.py \
  tests/rocm/test_r2o_launch_environment.py \
  tests/distributed/test_r2o_quickreduce_startup.py
```

These cover parsing, default versus explicit empty, component precedence,
typed limits, CMake/host-C++ agreement, launch environment forwarding and
early QR rejection. Full native builds and GPU execution remain required.

### Removed legacy tensor dump

`VLLM_W4A16_PTR_DEBUG` is intentionally no longer recognized. The former GPTQ decode debug branch wrote activation/output values and GPU pointer addresses to predictable files in `/tmp`, followed symlinks and forced device-to-host synchronization. Do not reintroduce data or address dumps in the serving path. The supported metadata-only tuning controls remain unchanged.
