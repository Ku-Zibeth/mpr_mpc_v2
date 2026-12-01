#!/usr/bin/env bash
# Focused NEW-cohort replication. Single endpoint declared before new outcomes.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
/home/kzb/anaconda3/envs/tdmpc2/bin/python -u - "$@" <<'PY'
from pathlib import Path
import datetime,json,sys,fcntl
import numpy as np
import torch
import evaluate_model_suite
from Experiments.common.io import ROOT,save_json,read_steps,sha
from Experiments.exp3.evaluation.engine import Runner
from Experiments.exp3.evaluation.paired import paired_origin
from Experiments.exp3.mechanism_followup.run import capture,tracker_branch,METHODS,fingerprints
from Experiments.exp3.mechanism_followup.analysis import execution

parent=Path(sys.argv[1]).resolve();out=Path(sys.argv[2]).resolve();out.mkdir(parents=True,exist_ok=True)
lock=(out/'.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
marker=out/'protocol.json';script=ROOT/'Experiments/exp3/mechanism_followup/replicate_tracking.sh'
if marker.exists():
    protocol=json.loads(marker.read_text())
    if protocol['script_sha256']!=sha(script) or protocol['collector_sha256']!=fingerprints():raise RuntimeError('Focused replication code changed')
else:
    base=json.loads((parent/'protocol.json').read_text());used=set(base['confirmation_scenes'])
    for folder in [ROOT/'scenarios',ROOT/'Experiments/exp3/splits']:
        for file in folder.glob('*.json'):
            try:
                a=json.loads(file.read_text());values=a.get('scenarios',[]) if isinstance(a,dict) else a
                if isinstance(values,list):used.update(v for v in values if type(v) is int)
            except ValueError:pass
    pool=np.array([s for s in range(7400000,7500000) if s not in used]);scenes=np.random.default_rng(20261231).choice(pool,size=30,replace=False).tolist()
    protocol=dict(base,name='same_reference_tracking_replication_v1',confirmation_scenes=scenes,
        registered_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),parent_experiment=str(parent),script_sha256=sha(script),
        collector_sha256=fingerprints(),primary_execution_metrics=[],
        sole_primary_contrast=['P1','Tracker'],sole_primary_metric='lateral_error_rms',sole_primary_window=10,
        selection_reason='Previous30 had a tracking reduction but did not pass12-way Holm. Independently replicate the specific tracking hypothesis, no algorithm or parameter changes.',
        inference='Fresh30 maps after hypothesis refinement; no relabeling of old datasets as independent; all comfort/safety/efficiency endpoints remain secondary.',
        stopping_rule='One focused30-map replication only; no map replacement or further threshold tuning based on outcomes.')
    save_json(marker,protocol)
    (out/'PROTOCOL.md').write_text('# Focused tracking replication, NEW30 maps\n\n'+json.dumps(protocol,indent=2)+'\n\n'
        'Single primary: originalWM+Q MPPI minus directTracker1s lateral RMSE under SAME frozen SAC reference. '
        'Other comparisons/endpoints are secondary. Bootstrap whole maps5000; paired two-sided sign-flip20000. '
        'No value/cost/weight/sampling/SAC/environment parameter changes. This tests combined control-module tracking, not isolated WM incremental benefit.\n')
if sha(ROOT/'models/wm200k_rl300k.pt')!=protocol['checkpoint_sha256']:raise RuntimeError('Frozen checkpoint mismatch')
runner=Runner(out,protocol['confirmation_scenes'],METHODS['P0'])
try:
    for index,scene in enumerate(protocol['confirmation_scenes'],1):
        done=out/'completed'/f'{scene}.json'
        if done.exists():continue
        save_json(out/'status.json',dict(status='running',stage='focused_tracking_replication',index=index,total=30,scene=scene))
        entry=capture(runner,scene,out/'sources/confirmation'/str(scene))
        if entry['available']:
            directory=out/entry['path'];origin=torch.load(directory/'origin_state.pt',map_location='cpu',weights_only=False)
            runner.replay_with_policy(origin)
            save_json(directory/'independent_policy_replay.json',dict(full_policy_prefix_verified=True))
            destination=out/'paired/confirmation'/str(scene)/f"{entry['step']:04d}"
            paired_origin(runner,directory,destination,protocol,METHODS,mode='fixed')
            file=destination/'results.json';pair=json.loads(file.read_text())
            if not any(b['method']=='Tracker' for b in pair['branches']):
                pair['branches'].append(tracker_branch(runner,origin,destination));pair['same_upstream_reference_all_methods']=True
                pair['upstream_reference_hash']=origin['reference_hash'];save_json(file,pair)
        save_json(done,entry);print('FOCUSED REPLICATION',index,'/30',scene,flush=True)
finally:runner.close()
stats=execution(out,out,'confirmation',protocol)
for r in stats:
    r['primary']=(r['method']=='P1' and r['baseline']=='Tracker' and r['window']==10 and r['metric']=='lateral_error_rms')
    r.pop('p_holm',None)
save_json(out/'layer2/confirmation_statistics.json',stats)
primary=next(r for r in stats if r['primary'])
save_json(out/'primary_result.json',primary)
text='# Independent focused tracking replication\n\n'
text+='This cohort was drawn AFTER the earlier hypothesis was formed but BEFORE its own outcomes. The sole primary endpoint is originalWM+Q MPPI minusTracker1s actual lateral tracking RMSE. It does not isolate WM benefit versusPhysical, and does not demonstrate overall safety or comfort improvement.\n\n'
text+='Primary result:\n\n'+json.dumps(primary,indent=2)+'\n\n'
text+='All endpoints, positive and negative:\n\n|Contrast|Window|Metric|Maps|Mean difference [95% CI]|p (secondary exploratory)|\n|---|---:|---|---:|---|---|\n'
for r in stats:
    text+=f"|{r['method']}−{r['baseline']}|{r['window']}|{r['metric']}|{r['maps']}|{r['mean']} [{r['ci95_low']},{r['ci95_high']}]|{r['p_two_sided']}|\n"
(out/'REPORT.md').write_text(text)
save_json(out/'status.json',dict(status='complete',completed_maps=30))
print('FOCUSED PRIMARY',json.dumps(primary),flush=True)
PY
