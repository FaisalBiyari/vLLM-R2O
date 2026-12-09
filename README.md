# R2O 0.12.0 — RDNA2 (gfx1030) vLLM Optimization

**One line:** a buildable vLLM 0.34 fork that makes **AMD RDNA2 / gfx1030** a
first-class, fast inference target. Upstream vLLM tunes ROCm for datacenter CDNA
parts; this fork fixes the workstation/pro RDNA2 path.

**Author:** Faisal Biyari (vLLM fork + ALU Attention)

## Quick start (one command)

```bash
git clone https://github.com/FaisalBiyari/vLLM-R2O.git && cd vLLM-R2O
./install-r2o.sh                      # builds a self-contained ./r2o-venv (Python 3.12 + ROCm SDK via pip — no system packages needed)
bash verify-r2o.sh                    # proves the R2O kernels are in the build (activate the venv first: source r2o-venv/bin/activate)
MODEL=/path/to/your-model bash serve.sh     # env-overridable: MODEL PORT TP GMU MTP NOYARN LOG
```

⚠️ **Hardware scope:** the R2O compute-kernel additions target **gfx1030 /
Navi 21** (RX 6800/6800 XT/6900 XT/6900 XTX, Radeon Pro
V620/W6800X/W6900X). Their architecture-specific dispatch remains restricted
to that family. Correction 5 also changes collective routing across ROCm,
including CDNA: QuickReduce requires group qualification, legacy custom-AR/AITER
IPC is withheld, and graph capture uses RCCL. See the
[optimization and hardware matrix](docs/OPTIMIZATIONS.md).

The current `serve.sh` retains the six tuned compute requests, preserves explicit environment overrides, and leaves QuickReduce and legacy custom AR off by default. See [environment policy](docs/R2O_ENVIRONMENT_POLICY.md). Full acceleration requires a compatible `alu_attn` companion wheel; the installer consumes it via `--alu-wheel` (see step 12). Current main checks the native attention ABI before selecting ALU; the historical release asset is not evidence of compatibility.

## Versions (read this first)

| Component | Version | What it is |
|---|---|---|
| **R2O** (this tree) | **0.12.0** | The RDNA2 optimization line (vLLM-side). |
| **vLLM** | 0.34.0 line (`0.34.1.dev0+g62d4bc3c7`) | The upstream base this is applied to. |
| **ALU Attention** | 0.13.1 (historical release) | Current main requires decode ABI 3 and attention integration ABI 1; rebuild/verify the companion. |

- **R2O** = the optimization work on top of vLLM → this tree.
- **ALU Attention** = the attention/kernel package + platform plugin → separate repo (`ALU`).
- **vLLM** = upstream, unchanged version. We never re-version vLLM.

## What R2O 0.12.0 adds (over stock vLLM 0.34)

- **ALU Attention backend, automatically eligible** — R2O selects its in-tree
  `ALU_ATTN` backend for compatible gfx1030 layers, with or without the
  companion platform plugin. FRESH / SPP / DEC use native HIP kernels.
  Unsupported configurations select another eligible backend automatically.
- **RDNA2 GPTQ 4-bit W4A16 kernels** — native decode + prefill GEMMs
  (`csrc/rocm/q_gemm_rdna2*.cu`, `qdq_4_rdna2.cuh`,
  `vllm/model_executor/kernels/linear/mixed_precision/rdna2_w4a16.py`).
- **gfx1030 skinny-GEMM wvSplitK** — wave32 split-K GEMM path for decode.
- **Gemma fused layer-norm** — `csrc/rocm/layernorm_gemma.cu` (Qwen3.8 norm path).
- **QuickReduce with coordinated RCCL fallback** — optional gfx1030 eager
  FP16 TP2/TP4 collectives using a rebuilt R2O ABI 1 module. Legacy ROCm
  custom AR and AITER IPC are withheld from serving; captured collectives use RCCL.
- **Independent native GPTQ outputs** (`rdna2_graph_keepalive.cuh`): the old global keepalive slots are retired; native GPTQ graph serving requires explicit qualification opt-in.
- **Wide unified attention + split-KV** — attention tuning for RDNA2.
- **Vendored `triton_kernels`** — shipped in-tree so the build never reaches out to git.
- **GDN static winners + scoped first-valid Triton config** — six explicitly
  reviewed GDN kernels on gfx1030 with the pinned AMD Triton build; other
  kernels retain stock autotuning. See [Triton selection](docs/R2O_TRITON_SELECTION.md).
- **MTP speculative decoding** works alongside all of the above
  (`serve.sh` `MTP=K` knob; `MTP=0` = off).

### Native GPTQ graph qualification (current main)

Native W4A16 uses independent, allocator-owned outputs (native ABI 2). The
historical persistent-slot workaround was removed because it could alias live
outputs and retain allocations indefinitely. By default, native GPTQ is
eligible when graph capture is disabled; if graphs are requested, automatic
selection tries another compatible linear backend. Explicitly forcing the
RDNA2 backend with incompatible graph settings fails at selection.

For hardware qualification only, set
`VLLM_ROCM_GFX1030_GPTQ_GRAPH=1` before starting vLLM to retain native GPTQ
under graph capture. Use `--enforce-eager` on the vLLM CLI to select native
GPTQ without graph capture. Other R2O optimizations, including the FP16
reference serving path, are not disabled by this GPTQ-specific gate. See
[graph safety and acceptance criteria](docs/R2O_GRAPH_SAFETY.md).
The earlier release measurements do not qualify the new allocator behavior.

### Numerical qualification (current main)

Correction 3 fixes GPTQ scale rounding, FP32 split-K accumulation, fused
Gemma RMSNorm residual precision, attention tile/cache addressing and GDN
sequence/precision dispatch. Native GPTQ now accumulates split partials in
FP32 and casts the final result once to FP16. Packed GDN prefill uses the
boundary-aware Triton implementation; native ALU dense GDN prefill remains
available for the supported dense layout. External gfx1030 QuickReduce is
limited to uncompressed FP16 pending additional codec qualification.

See [numerical validation and acceptance gates](docs/R2O_NUMERICAL_VALIDATION.md).
Historical serving benchmarks do not establish the performance or correctness
of the corrected source. Rebuild and qualify the exact current commit.

### ALU attention compatibility (current main)

The in-tree ALU integration requires runtime-reported gfx1030, matching FP16
or FP32 query/cache precision, supported rank-local head geometry, and native
decode ABI 3 / attention integration ABI 1. BF16 paged attention, quantized
KV, noncausal attention, sinks and other unsupported features are not admitted.
`ALU_DISABLE`, `ALU_DISABLE_BACKEND`, and `ALU_PLATFORM_COMPAT_ONLY` disable
this attention route. Automatic selection falls back before allocating the
backend; explicitly selecting incompatible `ALU_ATTN` fails at selection.
Uniform decode and verification graphs use paged device metadata, not captured
eager prefill decisions. See [ALU compatibility and qualification](docs/R2O_ALU_COMPATIBILITY.md).

### QuickReduce and distributed communication (current main)

Correction 5 requires group-wide agreement on the exact QuickReduce native
ABI, binary, configuration, distinct selected GPUs and every directed peer's
access and native atomic support. The gfx1030 profile remains FP16-only,
uncompressed, TP2/TP4 and at most 327680 bytes on a fully connected XGMI group.
Missing or incompatible libraries and unsupported groups use RCCL consistently;
native execution and collective-agreement failures propagate without retry.

The ALU platform uses the same in-tree collective policy. Legacy ROCm custom
AR and AITER IPC are withheld from serving until their independent protocols
are qualified; this also affects CDNA. Graph capture uses RCCL for both QR
profiles. These changes can affect performance and require fresh measurement.
Old companion QR binaries do not satisfy the new R2O ABI 1 contract.
Rebuild and qualify the exact native module before enabling QR. See
[QuickReduce eligibility, lifecycle and qualification](docs/R2O_QUICKREDUCE.md).
Native GPU, model and performance qualification remain pending.

### Hardware detection and explicit overrides (current main)

Correction 6 selects architecture from the requested visible GPU and removes
first-device architecture caches from the affected native dispatch paths.
Attention validation uses the current worker device. Architecture discovery
before HIP initialization resolves visibility without initializing the parent
process, including when an explicit HSA override requires a runtime probe.

`serve.sh` and the Docker image no longer inject
`HSA_OVERRIDE_GFX_VERSION=10.3.0`. Explicit operator settings remain supported
and are preserved verbatim. `PYTORCH_ROCM_ARCH` remains a build setting, not a
runtime compatibility check. The Docker entrypoint uses automatic attention
selection unless the user explicitly selects a backend. See
[hardware detection and qualification](docs/R2O_HARDWARE_DETECTION.md).

## The optimization switches

These are startup environment variables. The reference preset fills in unset compute switches only; explicit false or empty values remain off. See the [defaults and precedence table](docs/R2O_ENVIRONMENT_POLICY.md). Key preset defaults:

```
VLLM_ROCM_GFX1030_WVSPLITK=1        # skinny-GEMM wvSplitK
VLLM_ROCM_GFX1030_WIDE_UA=1         # wide unified attention
VLLM_ROCM_GFX1030_SPLITKV=1         # split-KV
VLLM_ROCM_GFX1030_CUSTOM_AR=0       # legacy route withheld in current serving
VLLM_ROCM_GFX1030_QUICK_REDUCE=0    # explicit opt-in only; compatible R2O ABI 1 required
VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE
VLLM_ROCM_USE_SKINNY_GEMM=1         # skinny GEMM
VLLM_TRITON_FORCE_FIRST_CONFIG=1    # scoped first-valid GDN config
VLLM_ROCM_GFX1030_GDN_STATIC_WINNERS=1 # gfx1030 GDN static configuration requests
```
Build-time: `VLLM_ROCM_GFX1030_WVSPLITK=1` at compile enables the C++ path too.

## Requirements

- Linux x86_64, **Python 3.12** — the installer provisions it via `uv --managed-python`; no system Python changes needed.
- ROCm stack comes from the AMD wheel indexes (pip), not system `/opt/rocm`:
  `rocm[libraries,devel,device-gfx1030]==10.1.0`,
  `torch==2.13.0+rocm10.1.0` (+ torchvision `0.28.0+rocm10.1.0`, torchaudio `2.11.0+rocm10.1.0`),
  AMD fork `triton==3.8.0+git669b31ac.rocm10.0.0` (prebuilt wheel picked automatically).
- ~15 GB disk for the venv + build, 1–2 CPU-hours for the HIP compile.
- 4× gfx1030 GPU for the reference config (W6800X / V620 / W6900X).
- A companion `alu_attn` wheel meeting the ABI gates above. The historical 0.13.1 release wheel is not yet qualified against current main; use a source-built, verified companion. The attention kernels live in the ALU repository.

## Build (manual path — what `install-r2o.sh` automates)

⚠️ Always `source <venv>/bin/activate` before building or running — a bare
venv-python without activation mixes system/host ROCm with the venv SDK and
aborts (MLIR double-register).

```bash
cd <this-tree>
# (no Rust step — the ROCm source build ships the Python frontend; the
#  reference wheel contains no Rust artifacts)

# 2) build install -- build env is MANDATORY:
#    WVSPLITK=1  -> compiles the R2O skinny-GEMM decode kernels (default OFF = plain vLLM)
#    TRITON_KERNELS_SRC_DIR -> the VENDORED kernels (build never reaches git)
export TRITON_KERNELS_SRC_DIR=$(pwd)/vllm/third_party/triton_kernels
VLLM_ROCM_GFX1030_WVSPLITK=1 CCACHE_NOHASHDIR=true \
  python -m pip install --no-build-isolation --no-deps .

# 3) ALU Attention (separate repo, build and verify a compatible wheel)
python -m pip install /absolute/path/to/compatible_alu_attn.whl
python -c "from vllm.v1.attention.backends.alu_policy import load_native; native, reason = load_native(); assert native is not None, reason"

# 4) optional QuickReduce: rebuild experimental/gfx1030/quickreduce/ from this
#    corrected source and qualify the resulting R2O ABI 1 module. Historical
#    alu_attn QR libraries are not assumed compatible. See docs/R2O_QUICKREDUCE.md.

# 5) verify the R2O kernels actually compiled in (must print > 0, not 0):
python - <<'PY'
import subprocess, vllm._rocm_C as c
n = subprocess.run(["nm", "-D", c.__file__], capture_output=True, text=True).stdout
print("wvSplitK symbols:", n.count("wvSplitK"))
assert n.count("wvSplitK") > 0, "R2O kernels MISSING - rebuild with VLLM_ROCM_GFX1030_WVSPLITK=1"
PY
python -c "import alu_attn; print('alu_attn', alu_attn.__version__)"
```

## Run (reference: Qwen3.8-27B fp16, TP4, XGMI hive)

```bash
export VENV=/path/to/your/venv
MODEL=/path/to/model bash serve.sh # starts the server, prints log + pidfile paths
# knobs: PORT(8000) TP(4) GU(0,1,2,3) GMU(0.92) MTP(2|0) NOYARN(1=262K plain)
```
Set MODEL explicitly and VENV if not using the installer default. LOG defaults
under the checkout's logs directory. Caches default under the operator's
XDG cache directory (or ~/.cache), with per-host and TP subdirectories.
Existing explicit cache settings are preserved; R2O_CACHE_ROOT sets the
common preset root. Historical files under scripts/ are archival templates,
not current launch instructions.

Then: `curl http://localhost:8000/v1/chat/completions` (OpenAI-compatible).
Stop: `kill $(cat <pidfile>)` (path printed at start).

## Reproducible port: `patches/`

`patches/` contains the full R2O delta as numbered `.patch` files plus
`00-added-files.txt`, and the port-kit scripts (`R2O-0.12.0-Apply.sh`,
MakeVenv, Relocate/Repoint) used to re-apply this delta onto a fresh upstream
checkout — the proven path from 0.11.1 → 0.34.0.

## Layout

```
.                        # full vLLM 0.34 source (upstream base)
csrc/rocm/               # + 6 new RDNA2 kernel files, 3 modified
vllm/v1/attention/backends/alu_attn.py   # the ALU_ATTN backend
vllm/model_executor/kernels/linear/mixed_precision/rdna2_w4a16.py  # W4A16 dispatch
vllm/third_party/triton_kernels/         # vendored Triton kernels
serve.sh                 # canonical 0.12.0 serve script (fp16, xgmi, MTP knob)
install-r2o.sh           # one-command installer (venv + SDK + torch + fork-triton + build + gates)
verify-r2o.sh            # kernel symbols + switches + GPU visibility + requested QR ABI
docs/OPTIMIZATIONS.md    # complete optimization catalog + hardware matrix + engagement proofs
experimental/gfx1030/    # quick-reduce (src + build.sh) + provenance
docker-r2o/              # ⚠ 0.11.0-generation image recipe (NOT re-validated on 0.34)
patches/                 # every R2O change as a .patch + apply/kit scripts
scripts/                 # per-host lab launch helpers (historical)
```

## Validate

- `bash verify-r2o.sh` after install (symbols, modules, switches and requested
  QuickReduce native ABI/profile; physical collective qualification is separate).
- Server comes up and ALU engagement is confirmed by **kernel names** in a
  trace/metrics (e.g. `gdn_dec_v4` / `m1_ksplit` present) or the ALU capability
  report lines (`ON`), not just boot lines.
- A temp=0 text smoke (deterministic known answer) before trusting any t/s number.
- A 240K-context decode runs (the RDNA2 long-context target).
- Tool-calling + reasoning work (`qwen3_coder` / `qwen3` parsers).

Smoke-validated 2026-12-05 on 4× W6800X XGMI: temp=0 correctness (391 / Paris /
13), tools pass, 51.5 t/s @ MTP:2.

## Docker (legacy recipe)

`docker-r2o/` is the **0.11.0-generation** self-sufficient image recipe. It has
not been re-validated against this 0.34 tree; use the venv path above, or
contribute the port.

## Lineage

- Base: vLLM 0.34.0 line (Apache-2.0, see `LICENSE`).
- Consumes: the separately distributed ALU Attention companion; consult its own LICENSE and NOTICE. The historical release used 0.13.1.
- Vendored `triton_kernels`: from the upstream Triton project (see its own
  license in `vllm/third_party/triton_kernels/`).
