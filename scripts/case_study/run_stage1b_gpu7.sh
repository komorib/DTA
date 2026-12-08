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
TASK_OUT=results/case_study/stage1b_causal
mkdir -p "$TASK_OUT/logs"
run_step() {
    local script_name="$1"
    shift
    "$PY" -u "scripts/case_study/$script_name" "$@" 2>&1 | tee "$TASK_OUT/logs/${script_name%.py}.log"
}
# CPU preparation and integration diagnostics are prepared by Codex. A failed
# intact baseline stops the command before any perturbed forward executes.
run_step 06_causal_pathway_ablation.py
run_step 07_case_causal_occlusion.py
# Reuse/wait for the actual-train CPU calculation; never substitute official metadata.
run_step prepare_stage1b_cpu.py --similarities-only
run_step 08_build_causal_feedback.py
# Run without tee so the package never snapshots its own growing output log.
"$PY" -u scripts/case_study/package_stage1b.py
