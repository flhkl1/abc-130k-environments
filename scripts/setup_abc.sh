#!/usr/bin/env bash
# Bootstrap upstream amazon-far/abc, MuJoCo assets for the 5 benchmark tasks,
# and the public ABC-130K real+sim bottles preview slice (no HF login required).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"

if [ ! -d "${ROOT_DIR}/abc" ]; then
  git clone https://github.com/amazon-far/abc.git "${ROOT_DIR}/abc"
fi

if [ ! -x "${PYTHON_BIN}" ]; then
  cd "${ROOT_DIR}"
  uv venv --python 3.12 .venv
  uv pip install --python "${PYTHON_BIN}" -e .
fi

cd "${ROOT_DIR}/abc"
ABC_CACHE="${ROOT_DIR}/data/abc_cache" "${PYTHON_BIN}" prepare.py --sim-task \
  put_plastic_bottles_in_bin \
  turn_mug_right_side_up \
  sort_lego_blocks \
  sort_nuts_and_bolts \
  sweep_away_paper_scraps_from_table

ABC_CACHE="${ROOT_DIR}/data/abc_cache" "${PYTHON_BIN}" prepare.py
echo "[done] Upstream ABC repo, 5-task MuJoCo assets, and real preview slice are ready."
