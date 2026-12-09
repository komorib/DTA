#!/usr/bin/env bash
set -euo pipefail
cd /home/user/wangzhiwen/GerNA-Bind
PY=/home/user/wangzhiwen/miniconda3/envs/gernabind/bin/python
export CUDA_VISIBLE_DEVICES=7
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
TASK_OUT=results/case_study/stage1c_supplement
mkdir -p "$TASK_OUT/logs"
run_step() {
    local script_name="$1"
    "$PY" -u "scripts/case_study/$script_name" 2>&1 | tee "$TASK_OUT/logs/${script_name%.py}.log"
}
run_step 08_mpn_3d_pathway_ablation.py
run_step 09_cohort_occlusion_100.py
run_step 10_plot_candidate_previews.py
run_step 11_build_supplement_feedback.py
"$PY" -u scripts/case_study/package_stage1c_results.py
