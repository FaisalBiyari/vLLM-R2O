# R2O Docker build and entrypoint — retired

Correction 9 retires the historical 0.11.0-generation image recipe.
It used an older vLLM/ALU/Torch stack, unverified downloads, and full working
tree copies. Correction 10 retires the legacy entrypoint too: it could expose
an unauthenticated frontend and accept arbitrary last-wins CLI overrides.
Do not build, serve or publish the historical image as current-main R2O.

Both build.sh and quickreduce_build.sh fail explicitly. Dockerfile also
fails from scratch without pulling an image. entrypoint.sh fails explicitly
even if a model or extra vLLM arguments are supplied. The historical files
and tuned settings remain in Git history; they are not current qualification.

Use the [verified native installer](../docs/R2O_INSTALLATION_SECURITY.md)
and [managed serving launcher](../docs/R2O_SERVING_SECURITY.md).
A replacement image must use the same approved dependency manifest and
wheel hashes, a digest-pinned base, clean tracked source context, native
and companion ABI gates, an isolated non-root runtime, explicit network
exposure policy with all-route authentication and TLS, owned process
lifecycle, and clean-room hardware qualification. Do not relabel an
existing image as corrected. Preserve explicit architecture overrides and
compute tuning only after qualification.
