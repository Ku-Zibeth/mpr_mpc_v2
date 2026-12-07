#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=egl PYTHONUNBUFFERED=1
if [[ -x /home/kzb/anaconda3/envs/tdmpc2/bin/python ]]; then
  experiment_python=/home/kzb/anaconda3/envs/tdmpc2/bin/python
else
  experiment_python=python
fi
# A source-only relocation can enlarge the recursive Python fingerprint of an
# existing Exp2/5 run. Resume such a run using its verified original snapshot;
# retain its immutable manifest instead of bypassing code-consistency checks.
resume_requested=false
output_dir=""
args=("$@")
for ((i=0;i<${#args[@]};i++)); do
  case "${args[i]}" in
    --resume) resume_requested=true ;;
    --output-dir) output_dir="${args[i+1]:-}" ;;
    --output-dir=*) output_dir="${args[i]#--output-dir=}" ;;
  esac
done
if [[ -n "$output_dir" && -f "$output_dir/LEGACY_B_REMOVED.json" ]]; then
  printf 'This directory retains the original A only. Use the new paired output directory.\n' >&2
  exit 1
fi
if [[ "$resume_requested" == true && -n "$output_dir" && -f "$output_dir/exp3_relocation_runtime.json" ]]; then
  saved_launcher="$output_dir/runtime_before_exp3_move/Experiments/run.sh"
  if [[ ! -f "$saved_launcher" ]]; then
    printf 'Missing original runtime snapshot for this run: %s\n' "$saved_launcher" >&2
    exit 1
  fi
  printf 'Resuming with the original verified experiment source: %s\n' "$saved_launcher"
  exec bash "$saved_launcher" "$@"
fi
"$experiment_python" -u Experiments/run_suite.py "$@"
