#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
PYTHON="${PYTHON:-python}"

cd "$ROOT"
export GPU_ID=7
export CUDA_VISIBLE_DEVICES=7
export PYTHONPATH="$ROOT/.codex_runtime/fullchain-molformer-early-kv-v1-20261112:$ROOT${PYTHONPATH:+:$PYTHONPATH}"

exec "$PYTHON" "$SCRIPT_DIR/capture_pair_pool_gpu7.py"
