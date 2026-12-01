#!/usr/bin/env bash
# Read-only secondary reuse; never modifies the running Experiment2/5 outputs.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
/home/kzb/anaconda3/envs/tdmpc2/bin/python -u - "$@" <<'PY'
from pathlib import Path
import json,sys
import evaluate_model_suite
from Experiments.common.io import save_json,atomic_csv,read_steps,sha
from Experiments.common.statistics import holm
from Experiments.exp3.mechanism_followup.analysis import measured,interval

out=Path(sys.argv[1]).resolve();source=Path(sys.argv[2]).resolve();protocol=json.loads((out/'protocol.json').read_text())
dest=out/'secondary_exp2_reuse';dest.mkdir(exist_ok=True);rows=[];sources=[]
for file in sorted((source/'exp2/fixed_reference_pairs').glob('*/pair.json')):
    p=json.loads(file.read_text())
    if not p.get('coverage',{}).get('available'):continue
    a,b=(p['checks'][m] for m in ['A_lattice_sac','B_mpr_mpc_lambda0p5_q'])
    if a['hashes']!=b['hashes'] or a['reference_hash']!=b['reference_hash']:raise RuntimeError('Historical paired start/reference mismatch')
    traces=[read_steps(file.parent/(m+'.jsonl.gz')) for m in ['A_lattice_sac','B_mpr_mpc_lambda0p5_q']]
    for w in [5,10]:
        n=min(w,*[len(t) for t in traces]);x,y=(measured(t[:n]) for t in traces)
        row=dict(scenario=p['coverage']['scenario'],origin_step=p['coverage']['origin_step'],window=w,common_steps=n)
        for k in x:row[k]=y[k]-x[k] if y[k] is not None and x[k] is not None else None
        rows.append(row)
    sources.append(dict(path=str(file),sha256=sha(file)))
atomic_csv(dest/'paired_differences.csv',rows);statistics=[]
fields=['lateral_error_rms','heading_error_rms','lateral_jerk_rms','longitudinal_jerk_rms','steering_rate_rms','mean_geometry_risk','unsafe_exposure',
    'body_clearance','road_clearance','discounted_return','cost','crash','out_of_road','mean_speed','mean_risk_gap']
for window in [5,10]:
    items=[r for r in rows if r['window']==window]
    for metric in fields:statistics.append(dict(window=window,metric=metric,origins=len(items),**interval(items,metric,protocol)))
primary=[r for r in statistics if r['window']==10 and r['metric'] in protocol['primary_execution_metrics'] and r['p_two_sided'] is not None]
for r,p in zip(primary,holm([r['p_two_sided'] for r in primary])):r['p_holm']=p
save_json(dest/'statistics.json',statistics);save_json(dest/'source_manifest.json',dict(sources=sources,
    interpretation='Retrospective supporting comparison: full Hybrid MPPI minus direct Tracker, identical frozen SAC reference. Does not isolate WM incremental effect or supply new independent confirmation.',
    all_saved_available_origins_used=True,original_results_modified=False))
text='# Retrospective Experiment2 same-reference reuse\n\n'
text+='All saved available origins are retained. Comparison: Lattice+SAC reference directly tracked versus the SAME reference with originalWM+Q MPPI. This can support total MPPI execution effects, not a separate WM-only causal effect. New30-map follow-up provides prospective confirmation.\n\n'
text+='|Window|Metric|Origins/maps|Hybrid−Tracker [95% CI]|Holm p (four1s outcomes)|\n|---|---|---|---|---|\n'
for r in statistics:text+=f"|{r['window']}|{r['metric']}|{r['origins']}/{r['maps']}|{r['mean']} [{r['ci95_low']},{r['ci95_high']}]|{r.get('p_holm')}|\n"
(dest/'REPORT.md').write_text(text);print('HISTORICAL SAME-REFERENCE REUSE',len(sources),'origins',flush=True)
PY
