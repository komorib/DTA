#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-/home/user/wangzhiwen/miniconda3/envs/gernabind/bin/python}"
export CUDA_VISIBLE_DEVICES=7
export GPU_ID=7
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
for MODEL in full 1d 3d; do
  if [[ ! -f "results/case_study/inference/$MODEL/complete.json" ]]; then
    "$PYTHON" -u scripts/case_study/01_extract_backbone_interp.py --model "$MODEL"
  fi
done
"$PYTHON" scripts/case_study/validate_inference.py
bash scripts/case_study/run_analysis_cpu.sh
