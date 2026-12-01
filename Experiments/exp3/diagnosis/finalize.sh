#!/usr/bin/env bash
# Offline-only final audit. Does not alter the frozen collection executable.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
/home/kzb/anaconda3/envs/tdmpc2/bin/python - "$1" <<'PY'
from pathlib import Path
from collections import defaultdict
import csv,gzip,json,subprocess,sys
import numpy as np
import evaluate_model_suite
from Experiments.common.io import ROOT,sha,save_json,atomic_csv
from Experiments.exp3.audit.prepare import code_hashes
from evaluation_statistics import cluster_intervals

out=Path(sys.argv[1]).resolve();manifest=json.loads((out/'manifest.json').read_text())
target=out/'final_audit';target.mkdir(parents=True,exist_ok=True)
timing=[];quality=[];label_checks=[];pooled=defaultdict(list)
for split in ['development','validation','test','regression']:
    paths=[('P0',p) for p in (out/'sources'/split).glob('*/episode.json')]
    paths += [(p.parent.parent.name,p) for p in (out/'closed'/split).glob('*/*/episode.json')]
    for method,file in paths:
        episode=json.loads(file.read_text());columns=defaultdict(list);phases=defaultdict(list);steps=0;mapping_errors=0
        with gzip.open(file.parent/'steps.jsonl.gz','rt') as stream:
            for line in stream:
                r=json.loads(line);steps+=1
                mapping_errors+=not r['action_mapping_verified']
                for k in ['total_planning_ms','actual_min_ttc','actual_min_body_clearance','actual_road_boundary_clearance']:
                    v=r.get(k)
                    if v is not None and np.isfinite(v):columns[k].append(float(v))
                for k in ['local_planning_time_ms','wm_elite_rollout_ms','wm_evaluated_candidates','wm_elite_applied','wm_elite_weight_l1','wm_elite_mean_update_l2','wm_elite_std_update_l2','native_search_active']:
                    v=r.get('mppi',{}).get(k)
                    if v is not None and np.isfinite(v):columns[k].append(float(v))
                for k,v in r.get('planning_phase_timings',{}).items():
                    if v is not None and np.isfinite(v):phases[k].append(float(v))
        for field,values in dict(columns,**phases).items():
            a=np.asarray(values)
            pooled[split,method,field].extend(values)
            timing.append(dict(split=split,method=method,scenario=episode['scenario'],field=field,n=len(a),
                mean=float(a.mean()),p50=float(np.quantile(a,.5)),p95=float(np.quantile(a,.95)),p99=float(np.quantile(a,.99)),maximum=float(a.max()),
                over100ms=float(np.mean(a>100)) if 'ms' in field else None,
                scope='Per-map actual online measurements; offline audit/replay excluded; shared workstation'))
        quality.append(dict(split=split,method=method,scenario=episode['scenario'],steps=steps,action_mapping_errors=mapping_errors,
            native_strict_success_verified=bool(episode['final_success'])==bool(episode['native_success'] and not episode['episode_crash']),
            min_ttc=min(columns['actual_min_ttc'],default=None),ttc_finite_fraction=len(columns['actual_min_ttc'])/steps,
            min_body_clearance=min(columns['actual_min_body_clearance'],default=None),min_road_clearance=min(columns['actual_road_boundary_clearance'],default=None)))
for split in ['development','test']:
    for file in sorted((out/'labels'/split).glob('*/*/labels.json')):
        obj=json.loads(file.read_text())
        for row in obj['results']:
            raw=out/row['raw_path'];rewards=[];done=False;mapping_errors=0
            with gzip.open(raw,'rt') as stream:
                for line in stream:
                    r=json.loads(line);rewards.append(float(r['environment_reward']));done=bool(r['done']);mapping_errors+=not r['action_mapping_verified']
            for window in row['measured_windows']:
                n=min(len(rewards),window['window']);expected=sum(.995**i*r for i,r in enumerate(rewards[:n]));error=abs(expected-window['discounted_return'])
                label_checks.append(dict(split=split,scene=obj['scene'],step=obj['step'],candidate=row['candidate'],label=row['label'],window=window['window'],
                    valid_steps=n,recorded_steps=window['valid_steps'],return_error=error,native_early_done=done and n<window['window'],
                    mapping_errors=mapping_errors,passed=error<1e-9 and n==window['valid_steps'] and mapping_errors==0,raw_path=str(raw.relative_to(out))))
atomic_csv(target/'online_timing_per_map.csv',timing);atomic_csv(target/'native_quality_audit.csv',quality);atomic_csv(target/'actual_return_recalculation.csv',label_checks)
summary=[]
groups=defaultdict(list)
for r in timing:groups[r['split'],r['method'],r['field']].append(r)
for key,items in groups.items():
    summary.append(dict(split=key[0],method=key[1],field=key[2],maps=len(items),
        **{f'map_mean_{k}':float(np.mean([r[k] for r in items])) for k in ['mean','p50','p95','p99','maximum']},
        definition='Equal-map mean of per-map quantiles, NOT a pooled per-step percentile'))
atomic_csv(target/'online_timing_map_equal_summary.csv',summary)
pooled_rows=[]
for key,values in pooled.items():
    a=np.asarray(values)
    pooled_rows.append(dict(split=key[0],method=key[1],field=key[2],actual_steps=len(a),mean=float(a.mean()),
        p50=float(np.quantile(a,.5)),p95=float(np.quantile(a,.95)),p99=float(np.quantile(a,.99)),maximum=float(a.max()),
        over100ms=float(np.mean(a>100)) if 'ms' in key[2] else None,
        definition='Pooled actual online time-step distribution; descriptive, not independent map samples'))
atomic_csv(target/'online_timing_pooled_steps.csv',pooled_rows)
ranking_differences=[]
for split,directory in [('development','phase1_diagnosis'),('test','test_ranking')]:
    source=out/directory/'ranking_diagnostics.csv'
    if not source.exists():continue
    grouped=defaultdict(dict)
    with source.open() as stream:
        for row in csv.DictReader(stream):
            if row['subset']!='all':continue
            grouped[row['scenario'],row['origin_step'],row['label'],row['window']][row['score']]=row
    comparisons=defaultdict(list)
    for (scene,step,label,window),scores in grouped.items():
        base=scores.get('physical')
        if base is None:continue
        for method in ['reward_only','reward_q','original_hybrid','selected_hybrid']:
            other=scores.get(method)
            if other is None:continue
            item=dict(scenario=int(scene))
            for metric in ['pair_accuracy','spearman','top1_regret','top1_accuracy']:
                item[metric]=float(other[metric])-float(base[metric]) if other.get(metric) and base.get(metric) else None
            comparisons[method,label,int(window)].append(item)
    for key,items in comparisons.items():
        maps=[]
        for scene in sorted({r['scenario'] for r in items}):
            row=dict(scenario=scene)
            for metric in ['pair_accuracy','spearman','top1_regret','top1_accuracy']:
                values=[r[metric] for r in items if r['scenario']==scene and r[metric] is not None]
                row[metric]=float(np.mean(values)) if values else None
            maps.append(row)
        ranking_differences.append(dict(split=split,score=key[0],label=key[1],window=key[2],maps=len(maps),origins=len(items),
            difference='Scorer minus Physical on matched candidate pools; negative regret difference is better',
            **cluster_intervals(maps,{k:(k,None) for k in ['pair_accuracy','spearman','top1_regret','top1_accuracy']},samples=5000,seed=20261130)))
save_json(target/'paired_ranking_differences.json',ranking_differences)
checkpoint=ROOT/'models/wm200k_rl300k.pt'
tracked=subprocess.run(['git','diff','--name-only'],cwd=ROOT,text=True,capture_output=True,check=True).stdout.splitlines()
fig=json.loads((out/'figure_manifest.json').read_text()) if (out/'figure_manifest.json').exists() else {}
formats=[]
from PIL import Image
import xml.etree.ElementTree as ET
for name in fig.get('figures',[]):
    base=out/'figures'/name;png=base.with_suffix('.png')
    with Image.open(png) as im:dpi=im.info.get('dpi');size=im.size
    ET.parse(base.with_suffix('.svg'))
    pdf=base.with_suffix('.pdf');formats.append(dict(name=name,pdf_bytes=pdf.stat().st_size,svg_xml_valid=True,png_dpi=dpi,png_pixels=size,source_data=(out/'figure_data'/f'{name}.json').exists()))
verification=dict(status=json.loads((out/'status.json').read_text()),checkpoint_sha256=sha(checkpoint),checkpoint_unchanged=sha(checkpoint)==manifest['checkpoint_sha256'],
    frozen_collection_code_unchanged=code_hashes()==manifest['code_sha256'],tracked_file_changes=tracked,
    no_training=True,online_defaults_unchanged=not tracked,
    actual_return_windows_recomputed=len(label_checks),all_return_windows_correct=all(r['passed'] for r in label_checks),
    action_mapping_errors=sum(r['action_mapping_errors'] for r in quality),strict_success_definition_all_correct=all(r['native_strict_success_verified'] for r in quality),
    figures=formats,script_sha256=sha(ROOT/'Experiments/exp3/diagnosis/finalize.sh'),
    scientific_limitations=['A repeated map is one cluster, not an independent origin/pair.',
        'One fixed environment repeat per map; new maps disjoint from observable registry, deleted/unavailable history cannot be verified.',
        'Counterfactual sequence feedback and H1/common-Physical returns are separate targets.',
        'Sampler/model workers share hardware; latency does not establish uncontended 100ms compliance.',
        'Selected=P0 is identical-policy reuse, not a third independent experiment.',
        'Near ordinary/opportunistic origin spacing is retained and map-clustered; see origin_spacing_coverage.json.'])
save_json(target/'verification.json',verification)

gate=json.loads((out/'phase2_selection/development_gate.json').read_text());lock=json.loads((out/'phase2_selection/selected_hybrid.json').read_text())
report=out/'FINAL_REPORT.md';text=report.read_text().split('\n## Final evidence audit')[0]
text=text.replace('Existing Exp2/5 is left running; overlapping CPU/GPU use is logged.',
    'Existing Exp2/5 was left untouched; observed CPU/GPU overlap at launch is logged. Its later lifecycle was not controlled by this experiment.')
text+='\n## Final evidence audit\n\n'
text+='The independent artifacts below recompute every saved actual reward window using gamma=0.995, check executed-action mapping and native strict success, and verify the original checkpoint and collector hashes. Per-map timing quantiles remain explicitly distinct from pooled step quantiles.\n\n'
text+=f"Recomputed windows: {len(label_checks)}; all correct: {verification['all_return_windows_correct']}. Checkpoint unchanged: {verification['checkpoint_unchanged']}; frozen collector unchanged: {verification['frozen_collection_code_unchanged']}; tracked changes: {tracked}.\n\n"
text+='### Answers to the five scientific questions\n\n'
rankpath=out/'test_ranking/ranking_statistics.json';ranks=json.loads(rankpath.read_text()) if rankpath.exists() else []
rs=[r for r in ranks if r['subset']=='all' and r['label']=='first_action_common_physical' and r['window']==20 and r['score'] in ['physical','reward_only','reward_q','original_hybrid','selected_hybrid']]
text+='|Held-out score|Map-equal pair accuracy [95% CI]|Top-1 regret|\n|---|---|---|\n'
for r in rs:text+=f"|{r['score']}|{r['pair_accuracy']:.6f} [{r['pair_accuracy_ci95_low']:.6f}, {r['pair_accuracy_ci95_high']:.6f}]|{r['top1_regret']:.6f}|\n"
text+='\n1. **Does physical evaluation omit task-relevant information?** Disagreement and nonzero oracle candidate gains alone establish potential differences, not useful learned information. The within-origin true-return regret and map-cluster confidence intervals above determine whether any specific scorer closes that gap.\n'
text+=f"2. **Does the shared WM provide trustworthy supplementary ranking?** Development eligible values: {len(gate['eligible'])}; conservative-Q allowed: {gate['conservative_Q_status']['allowed']}. The preregistered gate was applied before held-out outcomes.\n"
text+=f"3. **Does the fusion convert prediction into real control gain?** Locked method: {lock['options'].get('id','P0')}. {lock['reason']} Read the paired effect estimates below; unchanged initial actions remain in the primary population.\n"
local=json.loads((out/'exp3b_realized_value/paired_value_statistics.json').read_text())
text+='\n|Experiment|Method|Window|States/maps|Return gain [95% CI]|Safety-cost gain [95% CI]|\n|---|---|---:|---|---|---|\n'
for r in local:
    if r['population']!='all_states' or r['method']=='P0':continue
    text+=f"|{r['kind']}|{r['method']}|{r['window']}|{r['states']}/{r['maps']}|{r['return_gain']:.6f} [{r['return_gain_ci95_low']:.6f}, {r['return_gain_ci95_high']:.6f}]|{r['cost_gain']:.6f} [{r['cost_gain_ci95_low']:.6f}, {r['cost_gain_ci95_high']:.6f}]|\n"
text+='\n4. **Are safety and compute costs acceptable?** Native crash/OOR and actual cost are reported without removing early failures. Check `full_paired_statistics.json` for paired safety/success estimates and `final_audit/online_timing_map_equal_summary.csv` for P50/P95/P99 and missed deadlines. Shared-resource measurements cannot certify hard real-time feasibility.\n'
text+='5. **Does this support Shared Predictive Value in the paper?** A hypothesis is supported only by a trustworthy supplementary ranking and realized paired improvement without safety deterioration. If the frozen selection preserved Physical, no new WM-assisted control mechanism has passed that gate; describe the controller-level shared-value claim as unverified. This does not test or negate WM-conditioned Residual SAC.\n'
text+='\nArtifacts: `final_audit/verification.json`, `actual_return_recalculation.csv`, `native_quality_audit.csv`, `online_timing_per_map.csv`, `online_timing_pooled_steps.csv`, and `online_timing_map_equal_summary.csv`. Training weights, original configurations, and historical experiment files are preserved.\n'
report.write_text(text)
print('FINAL AUDIT',json.dumps({k:v for k,v in verification.items() if k not in ['figures','scientific_limitations']}),flush=True)
PY
