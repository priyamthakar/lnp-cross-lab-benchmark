#!/usr/bin/env bash
# Run one phase. The orchestrator verifies and downloads it before proceeding.
set -euo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8
exec python3 "$1/code/run_inventory.py" "$1" "$2" "$3" "$4"
