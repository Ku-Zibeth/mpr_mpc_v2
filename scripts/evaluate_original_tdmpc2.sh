#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=egl PYTHONUNBUFFERED=1
if [[ -x /home/kzb/anaconda3/envs/tdmpc2/bin/python ]]; then
  selected_python=/home/kzb/anaconda3/envs/tdmpc2/bin/python
else
  selected_python=python
fi
"$selected_python" -u tools/evaluate_original_tdmpc2.py --resume "$@"
