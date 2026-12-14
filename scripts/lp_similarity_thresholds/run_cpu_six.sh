#!/usr/bin/env bash
set -euo pipefail
cd /home/user/wangzhiwen/GerNA-Bind
PY=/home/user/wangzhiwen/miniconda3/envs/gernabind/bin/python
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONIOENCODING=utf-8
export PYTHONDONTWRITEBYTECODE=1
"$PY" -u scripts/lp_similarity_thresholds/check_lower_alignment.py
"$PY" -u scripts/lp_similarity_thresholds/extend_lower_thresholds.py
"$PY" -u scripts/lp_similarity_thresholds/build_six_threshold_results.py
"$PY" -u scripts/lp_similarity_thresholds/check_six_threshold_results.py
