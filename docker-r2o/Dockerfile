# =============================================================================
# R2O 0.11.0 — self-sufficient vLLM image for AMD RDNA2 (gfx1030) users
#
# What this image is:
#   A COMPLETE, pre-built vLLM 0.31.0 + R2O 0.11.0 (RDNA2 Optimization) serving
#   image. Nothing is compiled at run time. Pull it, attach your RDNA2 GPUs,
#   point it at a model, and serve.
#
# Contents (all pre-built):
#   - vLLM 0.31.0 with the R2O 0.11.0 delta (ALU_ATTN backend, RDNA2 GPTQ W4A16
#     kernels, gfx1030 wvSplitK, custom all-reduce, wide UA, split-KV, ...)
#   - ALU Attention 0.7.1 (the alu_attn kernel package)
#   - gfx1030 quick-reduce collective (.so built from source)
#   - ROCm 10.1.0 userspace + PyTorch 2.14.0 (gfx1030 device build)
#
# Target hardware (gfx1030 / RDNA2):
#   AMD Radeon PRO W6800 / W6800X / W6900X, Radeon PRO V620, or compatible RDNA2.
#   This image will NOT run on CDNA (MI210/MI300) or RDNA3 (7900/7800/8060).
#
# Host requirements:
#   - Docker Engine (>= 20.10)
#   - amdgpu kernel driver loaded (lsmod | grep amdgpu)
#   - RDNA2 GPU(s) attachable to the container (--device /dev/kfd + renderD*)
#   Build (reproducing this image) needs ~60 GB disk and a few hours; it does
#   NOT need a GPU.
#
# Build context layout (see build.sh):
#   Dockerfile, entrypoint.sh, LICENSE, README.md, quickreduce_build.sh
#   vllm/  = R2O vLLM tree (R2O 0.11.0)
#   alu/   = ALU Attention tree (0.7.1)
#
# Provenance: pinned commits in the LABELs. Reproduce with: bash build.sh
# =============================================================================
# syntax=docker/dockerfile:1

ARG BASE_IMAGE=rocm/dev-ubuntu-26.04:10.1.0-full

# ------------------------------------------------------------------ versions
ARG VLLM_VERSION=0.31.0
ARG R2O_TREE_COMMIT=unknown
# Real build date (set by build.sh via --build-arg BUILD_DATE=... at launch).
# Without it, org.opencontainers.image.created is inherited from the BASE
# image (the ROCm base build date) - wrong provenance on the published image.
ARG BUILD_DATE=unknown
ARG ALU_TREE_COMMIT=unknown
ARG ALU_VERSION=0.7.1
ARG TORCH_VERSION=2.14.0+rocm10.1.0
ARG TORCHVISION_VERSION=0.29.0a0+rocm10.1.0
ARG TORCHAUDIO_VERSION=2.11.0.3+rocm10.1.0
ARG TRITON_VERSION=3.8.0+git669b31ac.rocm10.1.0
# Parallel build jobs (Rust + C++ + HIP steps honor this).
ARG MAX_JOBS=8

# =============================== BUILD STAGE ===============================

# 0.11.0 port note (2026-10-15): torch/rocm pins moved to the 0.31.0-era stack
# (ROCm 10.1 wheel family). The ALU bootstrap `_rocm_sdk_devel` link below was
# validated for the 10.1.0 base (rocm/dev-ubuntu-26.04:10.1.0-full = /opt/rocm 10.1.0)
# (the 0.31.0 host flow uses `rocm-sdk init` from the `rocm[devel]` pip extras).

FROM ${BASE_IMAGE} AS builder

# Re-declare for stage scope (global ARGs before the first FROM go out of
# scope inside a stage; without this, ${TORCH_VERSION} etc. expand empty)
ARG VLLM_VERSION
ARG MAX_JOBS
ARG TORCH_VERSION
ARG TORCHVISION_VERSION
ARG TORCHAUDIO_VERSION
ARG TRITON_VERSION

ENV MAX_JOBS=${MAX_JOBS} \
    VLLM_TARGET_DEVICE=rocm \
    PYTORCH_ROCM_ARCH=gfx1030 \
    HSA_OVERRIDE_GFX_VERSION=10.3.0 \
    ROCM_HOME=/opt/rocm \
    ROCM_PATH=/opt/rocm \
    TORCH_BLAS_PREFER_HIPBLASLT=0 \
    PATH="/opt/venv/bin:/opt/rocm/llvm/bin:/opt/rocm/bin:${PATH}" \
    LD_LIBRARY_PATH="/opt/rocm/lib"

# --------------------------------- build toolchain
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential git curl ccache wget ca-certificates pkg-config \
        numactl libnuma-dev unzip \
    && rm -rf /var/lib/apt/lists/*

# uv + Python 3.13 + venv
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"
RUN uv python install 3.13 && uv python find 3.13 \
    && uv venv --python 3.13 --seed /opt/venv
RUN uv pip install --python /opt/venv/bin/python --upgrade \
        pip "setuptools>=77.0.3,<80.0.0" wheel packaging "cmake>=3.26.1,<4" ninja

# ------------------------- PyTorch ROCm 10 stack (whl-next index ONLY — the
# generic PyPI torch is CUDA; do NOT add --extra-index-url here)
RUN uv pip install --python /opt/venv/bin/python \
        --index-url https://stable.repo.amd.com/rocm/whl-next/ \
        "torch[device-gfx1030]==${TORCH_VERSION}" \
        "torchvision[device-gfx1030]==${TORCHVISION_VERSION}" \
        "torchaudio==${TORCHAUDIO_VERSION}" \
        "triton==${TRITON_VERSION}"

# AMD SMI + sitecustomize preload workaround (device_count fix)
# 10.1.0 base: /opt/rocm/share/amd_smi no longer ships top-level packaging
# (no pyproject.toml/setup.py; the package is the stdlib-only ctypes wrapper
# at share/amd_smi/amdsmi/), so the 10.0.0-era source install fails with
# "not a Python project". The amdsmi import root is exactly share/amd_smi,
# so a .pth pointing at it IS the install. Verified in the 10.1.0 base:
# import amdsmi + amdsmi_init() -> OK (no GPU needed for init).
RUN SITE_DIR=$(/opt/venv/bin/python -c 'import site; print(site.getsitepackages()[0])') \
    && echo "/opt/rocm/share/amd_smi" > "$SITE_DIR/rocm_amdsmi.pth" \
    && /opt/venv/bin/python -c "import amdsmi; amdsmi.amdsmi_init(); amdsmi.amdsmi_shut_down(); print('amdsmi .pth install OK:', amdsmi.__file__)"
RUN SITE_DIR=$(/opt/venv/bin/python -c 'import site; print(site.getsitepackages()[0])') \
    && cat > "$SITE_DIR/sitecustomize.py" <<'PY'
# Work around the PyTorch ROCm duplicate libamd_smi load-order issue.
try:
    import amdsmi
    amdsmi.amdsmi_init()
    amdsmi.amdsmi_shut_down()
except Exception:
    pass
PY
# ldd gate: the torch wheel's ROCm deps must resolve against this base image
RUN LT=/opt/venv/lib/python3.13/site-packages/torch/lib/libtorch.so \
    && (ldd "$LT" | grep -i "not found" && echo "FATAL: unresolved ROCm deps" && exit 1) \
    || echo "ldd gate: all libtorch deps resolved"

# -------------------------------------- R2O vLLM + ALU trees (from build ctx)
WORKDIR /opt/vllm
COPY vllm/ ./
COPY alu/ /opt/alu/

# vLLM ROCm requirements (PyPI; rocm.txt does not pin torch/triton)
RUN uv pip install --python /opt/venv/bin/python --upgrade scipy huggingface_hub \
    && uv pip install --python /opt/venv/bin/python -r requirements/rocm.txt \
    && uv pip install --python /opt/venv/bin/python "setuptools-rust"

# Rust (vLLM 0.31.0 builds vllm/vllm-rs tool-call parser). 0.31.0 moved
# the script from the tree root to tools/ (0.30.0-era path no longer
# exists there). The script self-locates (REPO_ROOT = script dir/..),
# auto-installs rustup if absent, and installs the toolchain pinned in
# rust-toolchain.toml. Egress needed (sh.rustup.rs + static.rust-lang.org).
ENV RUSTUP_INIT_SKIP_PATH_CHECK=yes
RUN bash tools/build_rust.sh

# ------------------- R2O build env gates (CRITICAL — env vars, not CMake flags)
# TRITON_KERNELS_SRC_DIR: use the VENDORED triton_kernels (no git fetch at build)
# VLLM_ROCM_GFX1030_WVSPLITK: gfx1030 skinny-GEMM wvSplitK path (CMake reads $ENV;
# a -D cmake flag does NOTHING — it is an env gate in CMakeLists.txt)
# CMAKE_ARGS: pin VLLM_GPU_ARCHES=gfx1030. MANDATORY in a GPU-less build
# container: setup.py never passes -DVLLM_GPU_ARCHES itself (the live-tree build
# scripts did), so CMake falls back to torch arch auto-detection, which finds
# no GPU in the container and resolves to an EMPTY arch set. An empty
# VLLM_GPU_ARCHES silently skips the ENTIRE gfx1030 section of CMakeLists.txt —
# both the wvSplitK skinny-GEMM path AND the W4A16 GPTQ kernels (the core of
# R2O) — while _rocm_C still builds/imports, which is exactly the
# "import OK but 0 wvSplitK symbols" failure this gate existed to catch.
# setup.py forwards CMAKE_ARGS verbatim to cmake (setup.py: other_cmake_args).
ENV TRITON_KERNELS_SRC_DIR=/opt/vllm/vllm/third_party/triton_kernels \
    VLLM_ROCM_GFX1030_WVSPLITK=1 \
    VLLM_GPU_ARCHES=gfx1030 \
    CMAKE_ARGS="-DVLLM_GPU_ARCHES=gfx1030"

# Build vLLM (R2O tree) as a self-contained wheel, then pip-install it into
# /opt/venv. (A `setup.py develop` egg-link would break in the slim runtime
# stage, so we ship a real install — same mechanism as the ALU wheel build.)
#
# DETERMINISM (hard-won): no shared ccache mount — a cache shared across
# context lineages produced NONDETERMINISTIC wheels (same Dockerfile, two
# different wheels: 0 vs 4,312 wvSplitK symbols). A full compile takes ~25 min
# once; the resulting LAYER is cached by BuildKit thereafter. Fresh cmake state
# (no stale /opt/vllm/build from a different configure) so the arch pin
# CMAKE_ARGS + VLLM_GPU_ARCHES reaches a clean CMakeCache.
#
# NOTE: the ROCm build tags the version `0.30.0+rocm100` (local tag), so the
# wheel is `vllm-0.31.0+rocm100-cp313-…whl` — glob by `vllm-*.whl`, not a
# hardcoded `0.30.0-` prefix (that misses the `+rocm100` tag).
RUN rm -rf /opt/vllm/build /opt/vllm/build_rocmC \
    && /opt/venv/bin/python -m pip wheel --no-deps --no-build-isolation --no-cache-dir \
        --wheel-dir /opt/wheels . > /tmp/vllm-build.log 2>&1 \
    || { tail -60 /tmp/vllm-build.log; exit 1; } \
    && tail -15 /tmp/vllm-build.log \
    && ls /opt/wheels/

# Wheel verification as a SEPARATE step (a heredoc inside the && chain above
# would break shell parsing — the heredoc body swallows the continuation).
# Verifies the just-built wheel IN-STEP: unzip _rocm_C via python zipfile (no
# unzip quirks, stderr never suppressed), require both the wvSplitK skinny-GEMM
# symbols and the gptq_gemm_rdna2 W4A16 symbols. On failure the cmake arch
# evidence is printed from the build log — a wheel missing the gfx1030 section
# fails HERE, at the moment of truth, with the diagnose-by.
RUN /opt/venv/bin/python - <<'PY'
import zipfile, glob, os, subprocess, sys
w = sorted(glob.glob("/opt/wheels/vllm-*.whl"))[0]
z = zipfile.ZipFile(w)
names = [n for n in z.namelist() if n.endswith("_rocm_C.abi3.so")]
print("wheel-verify: wheel =", w)
print("wheel-verify: _rocm_C entries:", names)
if not names:
    print("FATAL: vllm/_rocm_C.abi3.so missing from the built wheel")
    subprocess.run(["grep", "-nE",
                    "VLLM_GPU_ARCHES|Enabling gfx1030|Building skinny_gemms|Only gfx|No supported",
                    "/tmp/vllm-build.log"])
    sys.exit(1)
os.makedirs("/tmp/wvchk", exist_ok=True)
z.extract(names[0], "/tmp/wvchk")
f = os.path.join("/tmp/wvchk", names[0])
def count(pat):
    out = subprocess.run(["nm", "-D", f], capture_output=True, text=True).stdout
    return sum(1 for line in out.splitlines() if pat in line.lower())
ws, q = count("wvsplitk"), count("gptq_gemm_rdna2")
print(f"wheel-verify: wvSplitK symbols={ws} (need >=100), gptq_gemm_rdna2={q} (need >=1)")
if ws < 100 or q < 1:
    print("FATAL: gfx1030 section missing from the built wheel")
    subprocess.run(["grep", "-nE",
                    "VLLM_GPU_ARCHES|Enabling gfx1030|Building skinny_gemms|Only gfx|No supported",
                    "/tmp/vllm-build.log"])
    sys.exit(1)
print("wheel-verify: PASSED")
PY
RUN /opt/venv/bin/python -m pip install --no-deps --force-reinstall \
        /opt/wheels/vllm-*.whl

# Gate 1: the wvSplitK path actually compiled into _rocm_C. Assert via Python
# import of the INSTALLED wheel (setup.py packages vllm/_rocm_C.abi3.so into the
# wheel — see add_vllm_package_data + CMakeExtension("vllm._rocm_C")).
# CRITICAL: run from a NEUTRAL cwd (/root), NOT WORKDIR /opt/vllm. `python -c`
# puts the cwd on sys.path[0]; from /opt/vllm the *source* vllm package (no built
# .so — it's gitignored) shadows the installed site-packages/vllm (which has the
# .so), causing a false "No module named 'vllm._rocm_C'". The runtime entrypoint
# runs from / (WORKDIR), so it is unaffected.
RUN cd /root && /opt/venv/bin/python -c "import vllm, vllm._rocm_C as m; print('gate 1: imported vllm._rocm_C from', m.__file__)" \
    || { echo "GATE 1 DIAGNOSTIC (from /root): site-packages/vllm .so files:"; ls -la /opt/venv/lib/python3.13/site-packages/vllm/ | grep -E "\.so|_rocm" ; exit 1; }

# Gate 1b: the gfx1030 wvSplitK path actually compiled into the installed _rocm_C
# (the live production build has ~4,300 such symbols; a build missing the env
# gate would have none). Import passed above, so the file path is known-good.
RUN N=$(nm -D /opt/venv/lib/python3.13/site-packages/vllm/_rocm_C.abi3.so 2>/dev/null | grep -ic wvsplitk); \
    echo "gate 1b: wvSplitK symbol count = $N"; \
    [ "${N:-0}" -ge 100 ] || { echo "FATAL: wvSplitK path missing from _rocm_C"; exit 1; }

# Gate 2: the vendored triton_kernels were used (no git fetch in the build log)
RUN if grep -qE "fatal: (repository not found|could not read from remote)" /tmp/vllm-build.log; \
      then echo "FATAL: build fell back to a git fetch of triton_kernels"; exit 1; \
      else echo "gate 2: no triton_kernels git fetch (vendored copy used)"; fi

# ------------------------------ ALU Attention 0.7.1 (built IN the image) ----
# Built here from the published ALU source against the image's own torch
# (the official AMD rocm10.1.0 wheel). This is what makes the wheel
# publish-clean: any artifact compiled inside the image embeds only AMD's
# public build paths (/opt/rocm) — NEVER /home/<user>, hostnames, or IPs.
# (A host-built wheel bakes the host's torch C10 assert paths into the .so;
# that is exactly the /home/<user> residue we are eliminating.)
#
# ALU's build bootstrap (tools/activate_pytorch_rocm_sdk.sh) REQUIRES a
# `_rocm_sdk_devel` directory beside the torch package. The
# torch[device-gfx1030] wheel ships only `_rocm_sdk_core` (runtime libs), NOT
# the devel compiler — so we link `_rocm_sdk_devel` at the base image's
# ROCm 10.1.0 (/opt/rocm): the SAME ROCm version torch is built against
# (ABI-compatible; the same /opt/rocm fallback the quick-reduce build uses).
RUN SITE_DIR=$(/opt/venv/bin/python -c 'import site; print(site.getsitepackages()[0])') \
    && ln -sfn /opt/rocm "$SITE_DIR/_rocm_sdk_devel" \
    && ls -la "$SITE_DIR/_rocm_sdk_devel/bin/hipcc"
# --build-only = stage a clean snapshot, build the wheel (warning-free audit),
# install it into /opt/venv, and verify version/ABI/policy. GPU qualification
# is the host's job (a build container has no GPU). The build writes its
# reports under /opt/alu/qualification (builder-only; not shipped to runtime).
RUN cd /opt/alu \
    && ALU_ROCM_PYTHON=/opt/venv/bin/python VIRTUAL_ENV=/opt/venv \
       bash tools/rebuild_compiler_hardened.sh --build-only 2>&1 | tee /tmp/alu-build.log

# Gate 2b: the W4A16 GPTQ kernels are present in the installed _rocm_C (the
# other proof the gfx1030 CMake section ran — an empty VLLM_GPU_ARCHES would
# skip BOTH the wvSplitK skinny-GEMM path AND these GPTQ kernels). We assert on
# the BUILT ARTIFACT's symbols, NOT on a CMake configure log line: `pip wheel`
# only surfaces pip's own progress in /tmp/vllm-build.log, so CMake's
# message(STATUS "Enabling gfx1030…") is never in it — grepping for it is a
# guaranteed false-fail. (The wvSplitK path itself is already proven by Gate 1b.)
RUN Q=$(nm -D /opt/venv/lib/python3.13/site-packages/vllm/_rocm_C.abi3.so 2>/dev/null | grep -ic "gptq_gemm_rdna2"); \
    echo "gate 2b: gptq_gemm_rdna2 (W4A16 GPTQ) symbol count = $Q"; \
    if [ "${Q:-0}" -lt 1 ]; then echo "FATAL: W4A16 GPTQ kernels missing from _rocm_C (gfx1030 section skipped?)"; exit 1; fi

# Gate 3: alu_attn 0.7.1 installed with the right ABI/policy (from neutral cwd)
RUN cd /root && /opt/venv/bin/python - <<'PY'
import importlib.metadata as m, torch
from alu_attn import _C
assert m.version("alu_attn") == "0.7.1", m.version("alu_attn")
assert torch.version.hip, "not a ROCm torch"
assert getattr(_C, "DECODE_ABI_VERSION", 0) == 3, "wrong decode ABI"
assert getattr(_C, "COMPILER_POLICY_ID") == "alu-linux-cxx20-precise-v2"
print("gate 3: alu_attn", m.version("alu_attn"), "ABI", _C.DECODE_ABI_VERSION, _C.COMPILER_POLICY_ID)
PY

# ------------------------------ quick-reduce .so (from source, torch cpp_ext)
# The script COPY is intentionally LAST (next to its use): BuildKit COPY cache
# keys are per-file, so editing quickreduce_build.sh invalidates only from this
# COPY forward — never the 25-min wheel compile that precedes it.
# QR_SRC_ROOT: the quickreduce sources inside the R2O tree (WORKDIR is /opt/vllm,
# the script must not resolve sources from cwd).
# QR_OUT: /opt/quickreduce — the runtime stage COPYs the .so from here.
COPY quickreduce_build.sh /opt/quickreduce_build.sh
RUN VENV=/opt/venv \
    QR_SRC_ROOT=/opt/vllm/experimental/gfx1030/quickreduce \
    QR_OUT=/opt/quickreduce \
    bash /opt/quickreduce_build.sh

# ============================ BUILD VERIFICATION ============================
# (from a neutral cwd so `import vllm` resolves to the installed wheel, not the
#  source tree in /opt/vllm which has no built .so)
RUN cd /root && /opt/venv/bin/python - <<'PY'
import importlib.metadata as m, glob, vllm, vllm._C, vllm._rocm_C
print("vllm:", vllm.__version__)
assert vllm.__version__.startswith("0.31.0")
print("alu_attn:", m.version("alu_attn"))
so = glob.glob("/opt/quickreduce/qr_gfx1030_vllm031.so")
assert so, "quickreduce .so missing"
print("quickreduce .so:", so[0])
print("build gate: PASSED (no-GPU import check; GPU check at run time)")
PY

# PUBLISH-CLEAN GATE: no build-host residue in the installed artifacts. A
# wheel/obj compiled on a build machine bakes that host's paths + identity into
# the .so (e.g. torch C10 assert strings). The gate is deliberately GENERIC so
# THIS Dockerfile is itself publish-clean — it names no particular host, person,
# or network.
#   Hardcoded (catch every lab's residue by construction, no lab literal):
#     /home/<user>/      any build-machine home path (in-image builds use /opt)
#   Optional extra patterns: a lab supplies its OWN specifics at build time
#     (EXTRA_FORBID_PATTERNS env -> build.sh writes them to
#     forbid-extras.txt in the temp context -> COPY'd here; NEVER committed).
#     E.g. a boundary-anchored storage-root regex + the lab's specific IP.
#     Passed as a FILE, not an ARG/env: a regex full of [ ] ( ) would be
#     mangled by shell/ARG expansion through the RUN line. Keep the patterns
#     specific — a broad 10.x.x.x false-fires on upstream vLLM's own
#     10.0.0.1 example (weight_cache/daemon.py).
COPY forbid-extras.txt /opt/forbid-extras.txt
RUN /opt/venv/bin/python - <<'PY'
import os, re
pats = [re.compile(r"/home/[a-z0-9_]+/")]
extra = []
if os.path.isfile("/opt/forbid-extras.txt"):
    extra = [l.strip() for l in open("/opt/forbid-extras.txt") if l.strip()]
pats += [re.compile(p) for p in extra]
roots = ["/opt/venv/lib/python3.13/site-packages/vllm",
         "/opt/venv/lib/python3.13/site-packages/alu_attn",
         "/opt/quickreduce"]
hits = 0
for root in roots:
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            p = os.path.join(dirpath, fn)
            try:
                with open(p, "rb") as f:
                    data = f.read()
            except OSError:
                continue
            for pat in pats:
                if pat.search(data.decode("utf-8", "ignore")):
                    print("LEAK:", p, pat.pattern); hits += 1
assert hits == 0, f"{hits} build-host-identifier hits in shipped artifacts"
print(f"publish-clean gate: PASSED (0 build-host identifiers; {len(pats)} patterns, {len(extra)} lab extras)")
PY

# =============================== RUNTIME STAGE ===============================
FROM ${BASE_IMAGE} AS runtime

# Re-declare for LABEL scope (global ARGs are not visible inside a stage)
ARG R2O_TREE_COMMIT
ARG ALU_TREE_COMMIT
ARG TORCH_VERSION
ARG TRITON_VERSION
ARG BUILD_DATE

ENV VLLM_TARGET_DEVICE=rocm \
    PYTORCH_ROCM_ARCH=gfx1030 \
    HSA_OVERRIDE_GFX_VERSION=10.3.0 \
    ROCM_HOME=/opt/rocm \
    ROCM_PATH=/opt/rocm \
    TORCH_BLAS_PREFER_HIPBLASLT=0 \
    # ---- R2O RDNA2 optimization switches (runtime defaults; override freely) ----
    VLLM_ROCM_GFX1030_WIDE_UA=1 \
    VLLM_ROCM_GFX1030_SPLITKV=1 \
    VLLM_ROCM_GFX1030_WVSPLITK=1 \
    VLLM_ROCM_GFX1030_GDN_STATIC_WINNERS=1 \
    VLLM_ROCM_GFX1030_CUSTOM_AR=1 \
    VLLM_ROCM_GFX1030_QUICK_REDUCE=1 \
    VLLM_ROCM_GFX1030_QUICK_REDUCE_SO=/opt/quickreduce/qr_gfx1030_vllm031.so \
    VLLM_ROCM_USE_SKINNY_GEMM=1 \
    VLLM_TRITON_FORCE_FIRST_CONFIG=1 \
    VLLM_USE_NCCL_SYMM_MEM=0 \
    VLLM_USE_DEEP_GEMM=0 \
    TORCHINDUCTOR_BUNDLE_TRITON_INTO_FX_GRAPH_CACHE=0 \
    TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=8 \
    PATH="/opt/venv/bin:/opt/rocm/llvm/bin:/opt/rocm/bin:${PATH}" \
    LD_LIBRARY_PATH="/opt/rocm/lib"

# Pre-built venv (same path in both stages -> shebangs stay valid)
#
# uv-venv gotcha: /opt/venv/bin/python is a SYMLINK to the uv-managed CPython
# (/root/.local/share/uv/python/cpython-3.13-…/bin/python3.13), and pyvenv.cfg
# `home` points at the same place. Copying only /opt/venv leaves a dangling
# symlink in the runtime stage — every `python` in the image fails. Copy the
# managed interpreter tree at the SAME absolute path so the link + cfg resolve.
COPY --from=builder /root/.local/share/uv/python /root/.local/share/uv/python
COPY --from=builder /opt/venv /opt/venv
# sanity: the interpreter must resolve in the runtime (fails the build here,
# not the user's first `docker run`). Import-only, NO vllm --version: that
# command probes the device and a build container has no GPU (GPU checks
# happen at run time, on the host, via the entrypoint/serve test).
RUN /opt/venv/bin/python -c "import sys, vllm; print('runtime python:', sys.executable); print('runtime vllm:', vllm.__version__)"
# quick-reduce .so at its runtime location (built to /opt/quickreduce by QR_OUT)
COPY --from=builder /opt/quickreduce/qr_gfx1030_vllm031.so /opt/quickreduce/
# entrypoint + license + reference README
COPY entrypoint.sh /entrypoint.sh
COPY LICENSE /LICENSE
COPY README.md /opt/R2O-README.md
RUN chmod +x /entrypoint.sh

LABEL org.opencontainers.image.title="r2o-gfx1030" \
      org.opencontainers.image.description="Self-sufficient vLLM 0.31.0 + R2O 0.11.0 (RDNA2 Optimization) for AMD RDNA2 / gfx1030" \
      org.opencontainers.image.version="0.11.0" \
      org.opencontainers.image.vendor="Faisal Biyari" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.created="${BUILD_DATE}" \
      r2o.version="0.11.0" \
      r2o.vllm.version="0.31.0" \
      r2o.vllm.tree.commit="${R2O_TREE_COMMIT}" \
      r2o.alu.version="0.7.1" \
      r2o.alu.tree.commit="${ALU_TREE_COMMIT}" \
      r2o.torch.version="${TORCH_VERSION}" \
      r2o.triton.version="${TRITON_VERSION}" \
      r2o.target.gpus="AMD RDNA2 / gfx1030 (W6800/W6800X/W6900X/V620)" \
      r2o.run.example="docker run --rm -it --device /dev/kfd --device /dev/dri/renderD128 --device /dev/dri/renderD129 --device /dev/dri/renderD130 --device /dev/dri/renderD131 --device /dev/dri/card0 --device /dev/dri/card1 --device /dev/dri/card2 --device /dev/dri/card3 --security-opt seccomp=unconfined -p 8000:8000 -v /path/to/model:/model r2o-gfx1030:0.11.0 /model"

EXPOSE 8000
ENTRYPOINT ["/entrypoint.sh"]
CMD ["--version"]
