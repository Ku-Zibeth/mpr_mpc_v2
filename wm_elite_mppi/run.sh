#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=egl PYTHONUNBUFFERED=1
if [[ -x /home/kzb/anaconda3/envs/tdmpc2/bin/python ]]; then
  wm_elite_python=/home/kzb/anaconda3/envs/tdmpc2/bin/python
else
  wm_elite_python=python
fi
"$wm_elite_python" -u wm_elite_mppi/run_suite.py --resume "$@"
