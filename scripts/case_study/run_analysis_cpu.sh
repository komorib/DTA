#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-/home/user/wangzhiwen/miniconda3/envs/gernabind/bin/python}"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=""
"$PYTHON" -u scripts/case_study/02_mechanistic_stats.py
"$PYTHON" -u scripts/case_study/03_select_cases.py
"$PYTHON" -u scripts/case_study/04_plot_fig4.py
"$PYTHON" -u scripts/case_study/05_build_feedback_report.py
