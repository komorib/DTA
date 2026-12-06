#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
ENV_ROOT="${REPO_ROOT}/.codex_runtime/pim1_docking_env_gpu10"
MANIFEST="${REPO_ROOT}/.codex_runtime/pim1_docking/rcsb_prepared_v6/manifest.csv"
OUTPUT="${REPO_ROOT}/.codex_runtime/pim1_docking/task_b_vina_v2"

if [[ ! -x "${ENV_ROOT}/bin/python" ]]; then
  echo "Docking environment not found: ${ENV_ROOT}" >&2
  exit 1
fi
if [[ ! -f "${MANIFEST}" ]]; then
  echo "Prepared 19-complex manifest not found: ${MANIFEST}" >&2
  exit 1
fi

exec "${ENV_ROOT}/bin/python" \
  "${SCRIPT_DIR}/run_vina_task_b.py" \
  --manifest "${MANIFEST}" \
  --output "${OUTPUT}" \
  --vina "${ENV_ROOT}/bin/vina" \
  --pdb2pqr "${ENV_ROOT}/bin/pdb2pqr" \
  --mk-prepare-ligand "${ENV_ROOT}/bin/mk_prepare_ligand.py" \
  --mk-prepare-receptor "${ENV_ROOT}/bin/mk_prepare_receptor.py" \
  --mk-export "${ENV_ROOT}/bin/mk_export.py"
