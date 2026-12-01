#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
/home/kzb/anaconda3/envs/tdmpc2/bin/python - "$1" <<'PY'
from pathlib import Path
import json,sys
import numpy as np
import evaluate_model_suite
from Experiments.common.io import read_steps,atomic_csv,save_json,sha,ROOT

out=Path(sys.argv[1]).resolve();checks=[];progress=[];cache_scene=None;source=[]
for file in sorted((out/'exp3b_realized_value/h1').glob('*/*/results.json')):
    pair=json.loads(file.read_text());scene=pair['scenario'];step=pair['origin_step']
    if scene!=cache_scene:
        source=read_steps(out/'sources/test'/str(scene)/'steps.jsonl.gz');cache_scene=scene
    original=source[step-1:step-1+20]
    base=next(b for b in pair['branches'] if b['method']=='P0');actual=read_steps(out/base['raw_path'])
    same_length=len(actual)==len(original)
    action_error=max((float(np.max(abs(np.asarray(a['applied_action'])-b['applied_action']))) for a,b in zip(actual,original)),default=None)
    reward_error=max((abs(a['environment_reward']-b['environment_reward']) for a,b in zip(actual,original)),default=None)
    xy_error=max((float(np.linalg.norm(np.array([a['ego_x'],a['ego_y']])-np.array([b['ego_x'],b['ego_y']]))) for a,b in zip(actual,original)),default=None)
    checks.append(dict(scenario=scene,origin_step=step,length_equal=same_length,action_max_error=action_error,reward_max_error=reward_error,xy_max_error_m=xy_error,
        exact_reproduction=bool(same_length and action_error==0 and reward_error==0 and xy_error==0)))
    pre_progress=source[step-2]['route_completion'] if step>1 else None
    for branch in pair['branches']:
        trace=read_steps(out/branch['raw_path'])
        for w in [5,10,20]:
            selected=trace[:w]
            progress.append(dict(scenario=scene,origin_step=step,method=branch['method'],window=w,valid_steps=len(selected),
                native_progress_before_intervention=pre_progress,native_progress_end=selected[-1]['route_completion'],
                corrected_progress_from_pre=selected[-1]['route_completion']-pre_progress if pre_progress is not None else None,
                legacy_post_first_to_end_progress=selected[-1]['route_completion']-selected[0]['route_completion'],
                note='Corrected pre-step reference is real source native navigation progress; original raw labels are preserved'))
atomic_csv(out/'exp3b_realized_value/baseline_continuation_reproduction.csv',checks)
atomic_csv(out/'exp3b_realized_value/native_route_progress_corrected.csv',progress)
save_json(out/'exp3b_realized_value/effect_check_verification.json',dict(paired_origins=len(checks),
    exact_baseline_continuations=sum(c['exact_reproduction'] for c in checks),
    all_exact=all(c['exact_reproduction'] for c in checks) if checks else None,
    corrected_route_progress_rows=len(progress),script_sha256=sha(ROOT/'Experiments/exp3/diagnosis/effect_checks.sh'),
    future_true_states_not_used_online=True))
print('EFFECT CHECKS',len(checks),'baseline continuations;',sum(c['exact_reproduction'] for c in checks),'exact reproductions',flush=True)
PY
