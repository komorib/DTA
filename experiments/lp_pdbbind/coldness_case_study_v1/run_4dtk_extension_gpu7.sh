#!/usr/bin/env bash
set -euo pipefail
export GPU_ID=7
export CUDA_VISIBLE_DEVICES=7
exec /home/user/wangzhiwen/miniconda3/envs/gernabind/bin/python \
  experiments/lp_pdbbind/coldness_case_study_v1/score_4dtk_extension_gpu7.py "$@"
