#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PYTHON="${PYTHON:-python}"

cd "$ROOT"
exec "$PYTHON" "$ROOT/experiments/lp_pdbbind/coldness_case_study_v1/analyze_coldness_case_study.py" "$@"
