#!/usr/bin/env bash
# Correction 9 retired the unqualified Docker build. Correction 10 retires
# its entrypoint too; do not allow an old image's arbitrary argument
# overrides or expose an unqualified HTTP frontend.
printf '%s\n' 'ERROR: R2O legacy Docker entrypoint is retired. Use the current verified native serve.sh; see docker-r2o/README.md.' >&2
exit 2
