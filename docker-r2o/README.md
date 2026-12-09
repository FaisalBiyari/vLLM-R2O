# R2O Docker build — retired

Correction 9 retires the historical 0.11.0-generation image recipe.
It used an older vLLM/ALU/Torch stack, unverified downloads, and full working
tree copies. Do not build or publish it as current-main R2O.

Both build.sh and quickreduce_build.sh fail explicitly. Dockerfile also
fails from scratch without pulling an image. The old recipe is retained in
Git history; entrypoint.sh remains only for compatibility/security review
and is not a supported current image.

Use the [verified native installer](../docs/R2O_INSTALLATION_SECURITY.md).
A replacement image must use the same approved dependency manifest and
wheel hashes, a digest-pinned base, clean tracked source context, native
and companion ABI gates, an isolated non-root runtime, and clean-room
hardware qualification. Do not relabel an existing image as corrected.

Historical entrypoint behavior still preserves operator HSA settings,
automatic backend selection and opt-in collective requests as described in
[environment policy](../docs/R2O_ENVIRONMENT_POLICY.md). These source
properties do not qualify any published image.
