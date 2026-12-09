#!/usr/bin/env bash
# Historical profile compatibility wrapper. No source-tree or GPU overrides.
set -euo pipefail
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
# Preserve the legacy MTP_K request when present; canonical MTP takes priority.
export MTP="${MTP-${MTP_K-2}}"
exec bash "$REPO/serve.sh" "$@"
