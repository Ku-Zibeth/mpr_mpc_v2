#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=egl PYTHONUNBUFFERED=1
stage=all
output_dir=logs/exp3/cross_space_20261130
args=("$@")
for ((i=0;i<${#args[@]};i++)); do
  case "${args[i]}" in
    --stage) stage="${args[i+1]}" ;;
    --stage=*) stage="${args[i]#--stage=}" ;;
    --output-dir) output_dir="${args[i+1]}" ;;
    --output-dir=*) output_dir="${args[i]#--output-dir=}" ;;
    --help|-h) stage=help ;;
  esac
done
/home/kzb/anaconda3/envs/tdmpc2/bin/python -u Experiments/exp3/run.py "$@"
if [[ "$stage" == all ]]; then
  bash Experiments/exp3/diagnosis/auto_supplement.sh "$output_dir"
fi
