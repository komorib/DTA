#!/usr/bin/env bash
set -euo pipefail
cd /home/user/wangzhiwen/GerNA-Bind
PY=/home/user/wangzhiwen/miniconda3/envs/gernabind/bin/python
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONIOENCODING=utf-8
"$PY" -u scripts/lp_similarity_thresholds/check_alignment.py
"$PY" -u scripts/lp_similarity_thresholds/run_labels.py
"$PY" -u scripts/lp_similarity_thresholds/build_results.py
"$PY" -u scripts/lp_similarity_thresholds/check_results.py
