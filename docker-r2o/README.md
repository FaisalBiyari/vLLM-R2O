# R2O serving image (RDNA2 / gfx1030)

Builds a **self-sufficient** Docker image: pre-built vLLM + R2O delta +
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
