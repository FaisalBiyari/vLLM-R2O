#!/usr/bin/env bash
# Compatibility name: stop only the selected, managed R2O instance.
set -euo pipefail
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
if [[ $# != 0 ]]; then
  echo "Usage: PORT=8000 bash scripts/kill_vllm-python.sh" >&2
  echo "Use the same R2O_STATE_DIR as the selected server." >&2
  exit 2
fi
exec bash "$REPO/serve.sh" stop
