# R2O serving image (RDNA2 / gfx1030)

This is the historical image recipe; its dependency/build migration and hardware qualification remain outstanding. Do not treat it as a validated current-main image.

The recipe aims to build a **self-sufficient** Docker image: pre-built vLLM + R2O delta +
ALU Attention + quick-reduce. Nothing compiles at run time — pull, attach
RDNA2 GPUs, serve.

- Build: `ALU_TREE=/path/to/ALU-Attention-<ver> bash build.sh`
  → `r2o-gfx1030:<ver>` (needs ~60 GB disk + hours; **no GPU** — arch pinned)
- Run (AMD has no nvidia-container-toolkit — manual passthrough):
  `docker run --device /dev/kfd --device /dev/dri/renderD128
  --device /dev/dri/renderD129 --security-opt seccomp=unconfined
  -v /path/to/model:/model:ro -p 8000:8000 IMAGE /model`
  (full example in the image label `r2o.run.example`)
- `Dockerfile` = the full multi-stage recipe + in-build verification gates
  (wheel symbol counts, ALU ABI, quick-reduce, publish-clean artifact scan).
- `EXTRA_FORBID_PATTERNS` env (comma regexes): build-time-only extra
  publish-clean patterns (never committed).

## Runtime architecture and attention selection

The image's build target remains gfx1030. It does not set an HSA architecture
override during build or serving, and it does not export the compilation
target as a runtime architecture claim. If an intentional override is required
for a qualified deployment, pass it explicitly, for example
`-e HSA_OVERRIDE_GFX_VERSION=10.3.0`. An unset or explicitly empty value is
preserved.

The entrypoint now lets vLLM select a compatible attention backend automatically.
Explicit trailing `--attention-backend` arguments still request that backend
and must pass validation. These changes do not add code objects for GPU
architectures absent from the build. See the
[hardware detection contract](../docs/R2O_HARDWARE_DETECTION.md).

## Startup settings

The runtime image defaults QR and legacy custom AR to off and the QR codec to NONE. It no longer supplies an external QR library path. Pass explicit compatible settings only after rebuilding and qualifying the native module. The entrypoint accepts 1/0, true/false, yes/no, on/off (case-insensitive) for its Boolean knobs; explicit empty means false. See [environment policy](../docs/R2O_ENVIRONMENT_POLICY.md).
