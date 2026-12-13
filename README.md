# R2O 0.12.1-rc.1 — RDNA2 (gfx1030) vLLM Optimization

**One line:** an independently maintained vLLM 0.34 fork that makes **AMD RDNA2 / gfx1030** a
first-class, fast inference target. Upstream vLLM tunes ROCm for datacenter CDNA
parts; this fork fixes the workstation/pro RDNA2 path.

**Fork maintainer:** Faisal Biyari (R2O + ALU Attention)

**Release status:** qualification candidate, not an approved public release.
See [release integrity](docs/R2O_RELEASE_INTEGRITY.md) and
[final qualification](docs/R2O_FINAL_QUALIFICATION.md) for the ordered maintainer/lab execution plan, physical matrix and outstanding gates.
The evidence checker is not a release authorization; no device or binary
is qualified by source-level CI alone. The repository remains public while
qualification continues; see the [public continuation policy](docs/R2O_PUBLIC_RELEASE_AUDIT.md#public-repository-continuation-policy-2026-12-13).

## Quick start (one command with an approved dependency bundle)

Current main requires an independently approved wheel manifest. The release
lock has not yet been qualified or shipped. See
[verified installation](docs/R2O_INSTALLATION_SECURITY.md) before installing.
The historical release wheels are not evidence of current-main compatibility.
Publisher inspection confirmed the historical pins exist, but Torch's actual
Triton requirement differs from the historical R2O compiler pin. See the
[prequalification findings and comparison plan](docs/R2O_PREQUALIFICATION_RESEARCH.md).
Do not substitute the compiler, waive the metadata conflict, or treat the
publisher inventory as an approved installation lock.

```bash
git clone https://github.com/FaisalBiyari/vLLM-R2O.git && cd vLLM-R2O
./install-r2o.sh --lock /trusted/r2o-install-lock.json \
  --lock-sha256 "$APPROVED_LOCK_SHA256" --wheelhouse /trusted/wheels --skip-alu
source r2o-venv/bin/activate
bash verify-r2o.sh --core-only
MODEL=/path/to/your-model bash serve.sh
```

Once the approved dependency lock ships in the trusted release commit, the
plain `./install-r2o.sh` entry point will consume it automatically. Supply a
verified ALU wheel and its SHA-256 to enable the full profile.

⚠️ **Hardware scope:** the R2O compute-kernel additions target **gfx1030 /
Navi 21** (RX 6800/6800 XT/6900 XT/6900 XTX, Radeon Pro
V620/W6800X/W6900X). These are target-family examples, not a qualified compatibility list.
Their architecture-specific dispatch remains restricted to that family. Correction 5 also changes collective routing across ROCm,
including CDNA: QuickReduce requires group qualification, legacy custom-AR/AITER
IPC is withheld, and graph capture uses RCCL. See the
[optimization and hardware matrix](docs/OPTIMIZATIONS.md).

The current `serve.sh` retains the six tuned compute requests, preserves explicit environment overrides, and leaves QuickReduce and legacy custom AR off by default. See [environment policy](docs/R2O_ENVIRONMENT_POLICY.md). Full acceleration requires a compatible `alu_attn` companion wheel; the installer consumes it via `--alu-wheel` and mandatory `--alu-sha256`. Current main checks the native attention ABI before selecting ALU; the historical release asset is not evidence of compatibility.

## Versions (read this first)

| Component | Version | What it is |
|---|---|---|
| **R2O** (this tree) | **0.12.1-rc.1** | Unqualified candidate on the 0.12 optimization line. |
| **vLLM** | 0.34.0 line (`0.34.1.dev0+g62d4bc3c7`) | The upstream base this is applied to. |
| **ALU Attention** | 0.13.1 (historical release) | Current main requires decode ABI 3 and attention integration ABI 1; rebuild/verify the companion. |

- **R2O** = the optimization work on top of vLLM → this tree.
- **ALU Attention** = the attention/kernel package + platform plugin → separate repo (`ALU`).
- **vLLM** = upstream public version component, with an explicit R2O local version for candidate wheels (`0.34.1.dev0+r2o.0.12.1.rc1.rocm101.g<12-hex-commit>`). This is not an official upstream wheel.

## What the R2O 0.12 optimization line adds (over stock vLLM 0.34)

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

`serve.sh` does not inject
`HSA_OVERRIDE_GFX_VERSION=10.3.0`. Explicit operator settings remain supported
and are preserved verbatim. `PYTORCH_ROCM_ARCH` remains a build setting, not a
runtime compatibility check. The canonical launcher uses automatic attention
selection. The legacy Docker recipe and entrypoint are retired. See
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

## Requirements and verified source build

- Linux x86_64, trusted **Python 3.12** with venv support, and host build tools.
  An existing uv-managed Python is supported; no bootstrap script is executed.
- Independently approved, complete dependency lock for gfx1030 / ROCm 10.1,
  torch 2.13.0+rocm10.1.0 and the exact AMD Triton fork.
- Free disk space for both staged dependency wheels and a clean native build.
- For the reference workload, 4× gfx1030 GPUs (W6800X / V620 / W6900X).
- Optional current ALU companion wheel, with independently trusted hash and
  compatible ABI. The historical 0.13.1 wheel is not qualified against main.

The supported source-build path is the verified installer, not an unpinned
manual pip install. See [installation security](docs/R2O_INSTALLATION_SECURITY.md)
for lock preparation, artifact-only preflight, optional ALU installation,
build reports and outstanding qualification. Use a dedicated shell when
activating the resulting venv to select its ROCm SDK libraries.

Optional QuickReduce is a separate build/qualification of the corrected
experimental/gfx1030/quickreduce sources; see
[QuickReduce](docs/R2O_QUICKREDUCE.md). Do not assume a historical external
library meets the current ABI.

## Run (reference: Qwen3.8-27B fp16, TP4, XGMI hive)

```bash
export VENV=/path/to/your/venv
MODEL=/path/to/model bash serve.sh
# knobs: PORT(8000) TP(4) GU(0,1,2,3) GMU(0.92) MTP(0) NOYARN(1=262K plain)
# Use --detach to launch without following logs.
```

The tuned preset binds to 127.0.0.1 by default. Direct non-loopback binding
requires explicit R2O_ALLOW_REMOTE=1, a strong API key and TLS. The strict
guard protects all HTTP and WebSocket endpoints, including health and metrics.
Remote model code is disabled unless R2O_TRUST_REMOTE_CODE=1 is explicitly
requested after review. See [serving security](docs/R2O_SERVING_SECURITY.md)
for the remote configuration and migration instructions.

```bash
# Default local, unauthenticated configuration only:
curl --fail http://127.0.0.1:8000/health
PORT=8000 bash serve.sh status
PORT=8000 bash serve.sh logs
PORT=8000 bash serve.sh stop
```

Set MODEL explicitly and VENV if not using the installer default. Logs are
unique private files in the per-port state directory, under R2O_STATE_DIR
(default XDG_STATE_HOME/vllm-r2o or ~/.local/state/vllm-r2o).
Use the same account, port and state root for management. A start
confirmation is not model readiness. No process-name, numeric PID-file,
or GPU-device sweep is used for shutdown. Caches default under the
operator's XDG cache directory (or ~/.cache), with per-host and TP
subdirectories. Existing explicit cache settings are preserved;
R2O_CACHE_ROOT sets the common preset root.

## Reproducible port

The exact upstream ancestor is vLLM commit
`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`.
Use [the revision-verified port tool](docs/R2O_PORTING.md) to export the
complete committed delta (including binaries, new/deleted files and mode
changes), and reproduce the expected Git tree in a fresh base-only object
store and isolated index. Verify a release candidate in an independently
obtained upstream clone before publication.
The old numbered `patches/` files are historical 0.11.0 material only;
they do not reproduce current main. No old port-kit scripts are required.

## Layout

```
.                        # full vLLM 0.34 source (upstream base)
csrc/rocm/               # + 6 new RDNA2 kernel files, 3 modified
vllm/v1/attention/backends/alu_attn.py   # the ALU_ATTN backend
vllm/model_executor/kernels/linear/mixed_precision/rdna2_w4a16.py  # W4A16 dispatch
vllm/third_party/triton_kernels/         # vendored Triton kernels
serve.sh                 # canonical managed serve script (fp16, xgmi, MTP knob)
install-r2o.sh           # one-command installer (venv + SDK + torch + fork-triton + build + gates)
verify-r2o.sh            # kernel symbols + switches + GPU visibility + requested QR ABI
docs/OPTIMIZATIONS.md    # complete optimization catalog + hardware matrix + engagement proofs
experimental/gfx1030/    # quick-reduce (src + build.sh) + provenance
docker-r2o/              # retired build recipe and entrypoint
tools/r2o_port.py        # export and verify the exact committed delta
patches/                 # historical 0.11.0 patches; not current port inputs
scripts/                 # legacy names delegate to the canonical managed launcher
```

## Validate

The [R2O CI and qualification policy](docs/R2O_CI.md) defines the hosted
CPU gate, installed-runtime tests, real gfx1030/ALU/Triton/QR profiles,
and architecture isolation. Run `python3 -I -B tools/run_r2o_ci.py --plan`
to inspect the test matrix. CPU checks do not establish ROCm qualification. Use
`python3 -I -B tools/r2o_qualification.py plan` for the mandatory evidence
matrix; optional scopes must be explicitly approved and separately tested.
The inherited upstream Actions definitions are inactive references.

- `bash verify-r2o.sh` after full-profile install (use `--core-only` for core R2O; symbols, modules, switches and requested
  QuickReduce native ABI/profile; physical collective qualification is separate).
- Server comes up and ALU engagement is confirmed by **kernel names** in a
  trace/metrics (e.g. `gdn_dec_v4` / `m1_ksplit` present) or the ALU capability
  report lines (`ON`), not just boot lines.
- A temp=0 text smoke (deterministic known answer) before trusting any t/s number.
- A 240K-context decode runs (the RDNA2 long-context target).
- Tool-calling + reasoning work (`qwen3_coder` / `qwen3` parsers).

Historical 0.12.0 smoke result (2026-12-05 on 4× W6800X XGMI): temp=0
correctness (391 / Paris / 13), tools pass, 51.5 t/s @ MTP:2. These are not
qualification results for the current candidate; reproduce with the reviewed
benchmark configuration and approved artifacts.

## Docker (retired legacy recipe)

The unqualified 0.11.0-generation image recipe is retired. Its build helpers
and Dockerfile refuse to build; its entrypoint also refuses to start.
The old recipe and entrypoint are preserved in Git history.
Use the verified native installer. A future image needs the same approved
lock and native/hardware qualification. See [Docker status](docker-r2o/README.md).

## Lineage

- Base: vLLM 0.34.0 line (Apache-2.0, see `LICENSE`).
- Consumes: the separately distributed ALU Attention companion; consult its own LICENSE and NOTICE. The historical release used 0.13.1.
- Vendored `triton_kernels`: exact pinned ROCm/triton source, with its original
  license. See [third-party attribution](docs/R2O_THIRD_PARTY.md) and `NOTICE`.
