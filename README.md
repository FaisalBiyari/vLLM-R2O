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

⚠️ **Hardware reality:** every R2O kernel targets **gfx1030 / Navi 21** (RX 6800/6800 XT/6900 XT/6900 XTX, Radeon Pro V620/W6800X/W6900X). The build works on any Linux x86_64 PC; the *optimizations* engage only on gfx1030 — elsewhere you run stock vLLM. Full matrix + every optimization: **`docs/OPTIMIZATIONS.md`**.

The full optimization set (all 8 switches from 0.11.1 production) is active by default via `serve.sh`. `alu_attn` (attention/GDN kernels + platform plugin) is a **required companion wheel — attached on the Releases page**; the installer consumes it via `--alu-wheel` (see step 12).

## Versions (read this first)

| Component | Version | What it is |
|---|---|---|
| **R2O** (this tree) | **0.12.0** | The RDNA2 optimization line (vLLM-side). |
| **vLLM** | 0.34.0 line (`0.34.1.dev0+g62d4bc3c7`) | The upstream base this is applied to. |
| **ALU Attention** | 0.13.1 | The `alu_attn` kernel/platform package this tree runs with (pip install). |

- **R2O** = the optimization work on top of vLLM → this tree.
- **ALU Attention** = the attention/kernel package + platform plugin → separate repo (`ALU`).
- **vLLM** = upstream, unchanged version. We never re-version vLLM.

## What R2O 0.12.0 adds (over stock vLLM 0.34)

- **ALU Attention backend, auto-activated** — the `alu_attn` platform plugin
  claims gfx1030 by priority; no `--attention-backend` flag needed. The in-tree
  `ALU_ATTN` backend (`vllm/v1/attention/backends/alu_attn.py`) supplies the
  FRESH / SPP / DEC forward paths on HIP kernels.
- **RDNA2 GPTQ 4-bit W4A16 kernels** — native decode + prefill GEMMs
  (`csrc/rocm/q_gemm_rdna2*.cu`, `qdq_4_rdna2.cuh`,
  `vllm/model_executor/kernels/linear/mixed_precision/rdna2_w4a16.py`).
- **gfx1030 skinny-GEMM wvSplitK** — wave32 split-K GEMM path for decode.
- **Gemma fused layer-norm** — `csrc/rocm/layernorm_gemma.cu` (Qwen3.8 norm path).
- **Custom all-reduce / quick-reduce** — fast TP collectives on gfx1030
  (`--enable-custom-all-reduce` on 0.34; QR `.so` ships inside the `alu_attn` wheel).
- **Independent native GPTQ outputs** (`rdna2_graph_keepalive.cuh`): the old global keepalive slots are retired; native GPTQ graph serving requires explicit qualification opt-in.
- **Wide unified attention + split-KV** — attention tuning for RDNA2.
- **Vendored `triton_kernels`** — shipped in-tree so the build never reaches out to git.
- **GDN static winners + force-first Triton config** — determinism for
  Mamba/hybrid models (Qwen3.8).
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

## The optimization switches

All are **environment variables** (see `serve.sh` for the full set). Key ones:

```
VLLM_ROCM_GFX1030_WVSPLITK=1        # skinny-GEMM wvSplitK
VLLM_ROCM_GFX1030_WIDE_UA=1         # wide unified attention
VLLM_ROCM_GFX1030_SPLITKV=1         # split-KV
VLLM_ROCM_GFX1030_CUSTOM_AR=1       # custom all-reduce
VLLM_ROCM_GFX1030_QUICK_REDUCE=1    # quick-reduce (needs the .so from alu_attn)
VLLM_ROCM_USE_SKINNY_GEMM=1         # skinny GEMM
VLLM_TRITON_FORCE_FIRST_CONFIG=1    # deterministic Triton config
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
- **`alu_attn` 0.13.1** wheel — **attached as an asset on this repo's Releases page** (also in the ALU repository releases). The attention kernels live there, not in this tree.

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
export VLLM_ROCM_GFX1030_WVSPLITK=1
export TRITON_KERNELS_SRC_DIR=$(pwd)/vllm/third_party/triton_kernels
CCACHE_NOHASHDIR=true \
  python -m pip install --no-build-isolation --no-deps .

# 3) ALU Attention 0.13.1 (separate repo, wheel install into the same venv)
python -m pip install alu_attn-0.13.1-*.whl

# 4) quick-reduce .so — on 0.12.0 the QR .so ships inside the alu_attn wheel
#    (qr_gfx1030_vllm034.so); experimental/gfx1030/quickreduce/ keeps the source
#    + build recipe for the from-scratch path.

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
bash serve.sh            # starts the server, prints log + pidfile paths
# knobs: PORT(8000) TP(4) GU(0,1,2,3) GMU(0.92) MTP(2|0) NOYARN(1=262K plain)
```
On a machine outside the lab: edit the two lab defaults at the top of
`serve.sh` — MODEL= (model path) and LOG= (log/pidfile base; the lab default
lives on the `/sync` share). Everything else is env or knobs above.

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
verify-r2o.sh            # post-install proof (nm kernel gates + switches + GPU visibility)
docs/OPTIMIZATIONS.md    # complete optimization catalog + hardware matrix + engagement proofs
experimental/gfx1030/    # quick-reduce (src + build.sh) + provenance
docker-r2o/              # ⚠ 0.11.0-generation image recipe (NOT re-validated on 0.34)
patches/                 # every R2O change as a .patch + apply/kit scripts
scripts/                 # per-host lab launch helpers (historical)
```

## Validate

- `bash verify-r2o.sh` after install (static gates: symbols, modules, switches).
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
- Consumes: ALU Attention 0.13.1 (Apache-2.0, separate repo).
- Vendored `triton_kernels`: from the upstream Triton project (see its own
  license in `vllm/third_party/triton_kernels/`).
