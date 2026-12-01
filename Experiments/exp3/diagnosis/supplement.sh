#!/usr/bin/env bash
# Separate OFFLINE analysis: adding this does not change frozen collector code.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
/home/kzb/anaconda3/envs/tdmpc2/bin/python -u - "$@" <<'PY'
from pathlib import Path
import itertools,json,sys,time
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr,kendalltau
import torch
import evaluate_model_suite
from evaluation_statistics import cluster_intervals
from Experiments.common.io import ROOT,save_json,atomic_csv,sha
from Experiments.exp3.diagnosis.analyze import datasets,ranking
from Experiments.exp3.evaluation.engine import Runner
from Experiments.exp3.scoring.local_mppi import clone_for,cpu
from Experiments.exp3.scoring.value import DecomposedValue

out=Path(sys.argv[1]).resolve();split=sys.argv[2] if len(sys.argv)>2 else 'development'
final_values='--final-values' in sys.argv[3:];manifest=json.loads((out/'manifest.json').read_text());p=manifest['protocol']
target=out/('phase1_diagnosis' if split=='development' else 'exp3a_ranking')/'supplement';target.mkdir(parents=True,exist_ok=True)
cohort=list(datasets(out,split));ranking_rows=[];disagreements=[];errors=[];pairs=[]
for labels,data,origin_path in cohort:
    scene,step=labels['scene'],labels['step']
    for iteration in range(4):
        prefix=f'i{iteration}_';a=data[prefix+'physical_scores'];v=data[prefix+'wm_scores']
        valid=[(i,j) for i,j in itertools.combinations(range(8),2) if abs(a[i]-a[j])>1e-6 and abs(v[i]-v[j])>1e-6]
        beta=float(data.get('physical_beta',.5));pl=beta*(a-a.max());floor=max(.01,.001*float(np.mean(abs(v))));guard=np.std(v)>floor
        wl=.5*(v-v.mean())/v.std() if guard else np.zeros_like(v)
        disagreements.append(dict(scenario=scene,origin_step=step,iteration=iteration,
            spearman=float(spearmanr(a,v).statistic) if np.ptp(a)>0 and np.ptp(v)>0 else None,
            kendall=float(kendalltau(a,v).statistic) if np.ptp(a)>0 and np.ptp(v)>0 else None,
            all_pairs=28,effective_score_pairs=len(valid),near_score_ties=28-len(valid),
            pair_disagreement=float(np.mean([(a[i]-a[j])*(v[i]-v[j])<0 for i,j in valid])) if valid else None,
            top1_agreement=int(np.argmax(a)==np.argmax(v)),top3_overlap=len(set(np.argsort(-a)[:3])&set(np.argsort(-v)[:3]))/3,
            physical_logits_min=float(pl.min()),physical_logits_max=float(pl.max()),physical_logits_std=float(pl.std()),
            wm_logits_min=float(wl.min()),wm_logits_max=float(wl.max()),wm_logits_std=float(wl.std()),
            wm_noise_guard=bool(guard),wm_noise_floor=floor,
            original_search_mean_delta=float(np.linalg.norm(data[f'original_i{iteration}_mean']-data[prefix+'mean'])),
            original_search_std_delta=float(np.linalg.norm(data[f'original_i{iteration}_std']-data[prefix+'std'])),
            final_action_changed=not np.array_equal(data['physical_selected_action'],data['original_hybrid_selected_action'])))
    for label in ['sequence_feedback','first_action_common_physical']:
        lookup={r['candidate']:r for r in labels['results'] if r['label']==label}
        for truth_window in ([5,10] if label=='sequence_feedback' else [5,10,20]):
            windows={i:next((w for w in lookup[i]['measured_windows'] if w['window']==truth_window),None) for i in range(1,9)}
            if any(w is None for w in windows.values()):continue
            truth=np.array([windows[i]['discounted_return'] for i in range(1,9)])
            for H in [5,10]:
                prefix='i0_wm_' if H==5 else 'i0_wm10_'
                if prefix+'prefix_reward' not in data:continue
                reward=data[prefix+'prefix_reward'];q=data[prefix+'discounted_terminal_q']
                for name,score in [('reward',reward),('reward_q',reward+q)]:
                    ranking_rows.append(dict(scenario=scene,origin_step=step,label=label,real_window=truth_window,predicted_horizon=H,
                        score=name,matching_sequence_horizon=label=='sequence_feedback' and H==truth_window,
                        **ranking(score,truth,epsilon=p['return_tie_epsilon'])))
            if label=='first_action_common_physical' and truth_window==20:
                for i,j in itertools.combinations(range(8),2):pairs.append(dict(scenario=scene,origin_step=step,i=i,j=j,
                    physical_delta=float(data['i0_physical_scores'][i]-data['i0_physical_scores'][j]),
                    predicted_value_delta=float(data['i0_wm_scores'][i]-data['i0_wm_scores'][j]),
                    actual_H1_return_delta=float(truth[i]-truth[j]),
                    difference_error=float((data['i0_wm_scores'][i]-data['i0_wm_scores'][j])-(truth[i]-truth[j])),
                    target_mismatch='5-step+TD-Actor Q versus20-step Physical continuation: descriptive difference error, not calibrated H1 value'))
        if label=='sequence_feedback':
            for candidate in range(1,9):
                rows_path=out/lookup[candidate]['raw_path']
                from Experiments.common.io import read_steps
                rows=read_steps(rows_path)
                for H in [5,10]:
                    prefix='i0_wm_' if H==5 else 'i0_wm10_';ak='i0_applied_actions' if H==5 else 'i0_applied_actions10'
                    if prefix+'reward_sequence' not in data:continue
                    actual=rows[:H];n=len(actual);i=candidate-1
                    predicted_reward=data[prefix+'reward_sequence'][i,:n];real_reward=np.array([r['environment_reward'] for r in actual])
                    action_pred=data[ak][i,:n];action_actual=np.array([r['applied_action'] for r in actual])
                    pred_xy=data['i0_physical_states'][i,1:n+1,:2] if H==5 else None
                    real_xy=np.array([[r['ego_x'],r['ego_y']] for r in actual])
                    errors.append(dict(scenario=scene,origin_step=step,candidate=candidate,horizon=H,valid_steps=n,
                        early_terminated=n<H,reward_mae=float(np.mean(abs(predicted_reward-real_reward))),
                        predicted_discounted_return=float(data[prefix+'prefix_reward'][i]),
                        actual_discounted_return=sum(.995**t*r for t,r in enumerate(real_reward)),
                        feedback_action_rmse=float(np.sqrt(np.mean((action_pred-action_actual)**2))),
                        physical_xy_rmse=float(np.sqrt(np.mean(np.sum((pred_xy-real_xy)**2,axis=1)))) if pred_xy is not None else None,
                        attribution='Includes physical feedback-control mismatch; not pure latent dynamics error'))
atomic_csv(target/'physical_wm_ranking_disagreement.csv',disagreements)
atomic_csv(target/'horizon5_10_ranking.csv',ranking_rows);atomic_csv(target/'actual_prediction_error.csv',errors);atomic_csv(target/'paired_value_difference_errors.csv',pairs)
summaries=[];by=defaultdict(list)
for r in ranking_rows:
    if r.get('available'):by[r['label'],r['real_window'],r['predicted_horizon'],r['score']].append(r)
for key,rows in by.items():
    maps=[]
    for scene in sorted({r['scenario'] for r in rows}):
        item=dict(scenario=scene)
        for field in ['pair_accuracy','spearman','top1_regret']:
            v=[r[field] for r in rows if r['scenario']==scene and r.get(field) is not None and np.isfinite(r[field])]
            item[field]=float(np.mean(v)) if v else None
        maps.append(item)
    summaries.append(dict(label=key[0],real_window=key[1],predicted_horizon=key[2],score=key[3],origins=len(rows),maps=len(maps),
        **cluster_intervals(maps,{f:(f,None) for f in ['pair_accuracy','spearman','top1_regret']},samples=5000,seed=20261130)))
save_json(target/'horizon5_10_statistics.json',summaries)
if final_values and cohort:
    runner=Runner(out,manifest['splits'][split],p['methods']['P0'])
    try:
        for labels,data,origin_path in cohort:
            marker=target/'final_pool_values'/f"{labels['scene']}_{labels['step']}.json"
            if marker.exists():continue
            origin=torch.load(origin_path/'origin_state.pt',map_location='cpu',weights_only=False);obs,source=runner.restore(origin)
            planner=runner.agent.planner;inputs=runner.mp.last_inputs;result={};horizon_timing={}
            for H,key in [(5,'i0_applied_actions'),(10,'i0_applied_actions10')]:
                if key not in data:continue
                controls=inputs['baseline'].new_tensor(data[key]);torch.cuda.synchronize()
                started=time.perf_counter();v=DecomposedValue(planner.evaluator,H)(inputs['z_t'],controls);torch.cuda.synchronize()
                horizon_timing[str(H)]=dict(batch_candidates=len(controls),horizon=H,offline_wall_ms=1000*(time.perf_counter()-started),
                    scope='Offline batched replay; shared workstation; not online planner latency')
            for method,options in [('P0',p['methods']['P0']),('P1',p['methods']['P1'])]:
                local=clone_for(planner,options);local.generator.set_state(origin['generator'])
                chosen=local.plan(inputs['z_t'],inputs['baseline'],eval_mode=True,tracking_evaluator=inputs['tracking_evaluator'],tracking_context=inputs['tracking_context'])
                physical=local._capture.last;value=DecomposedValue(planner.evaluator,5)(inputs['z_t'],inputs['baseline'].new_tensor(physical['applied_actions']))
                score=cpu(value['scores']);floor=max(.01,.001*float(np.mean(abs(score))));valid=bool(np.std(score)>floor)
                result[method]=dict(physical_score=physical['score'],wm_value=score,wm_prefix_reward=cpu(value['prefix_reward']),
                    wm_terminal_q=cpu(value['terminal_q']),physical_selected=int(chosen.metrics['selected_source_code']),
                    wm_preferred=int(np.argmax(score)) if valid else None,value_resolvable=valid,
                    predicted_preference_excluded_by_physical_selection=bool(valid and int(np.argmax(score))!=int(chosen.metrics['selected_source_code'])),
                    pool=['SAC baseline','weighted mean','best physical sample'])
            save_json(marker,dict(scenario=labels['scene'],origin_step=labels['step'],prediction_only=True,
                source_state_action_reference_verified=True,model_sha256=manifest['checkpoint_sha256'],methods=result,offline_horizon_timing=horizon_timing))
            print('OFFLINE FINAL-POOL VALUES',labels['scene'],labels['step'],flush=True)
    finally:runner.close()
report='# Supplementary offline mechanism diagnosis\n\n'
expected=p[f'{split}_label_states']
report+=f'Actual-labelled origins: {len(cohort)}/{expected}; split: {split}; complete={len(cohort)>=expected}. Score disagreement is NOT evidence of correct task ranking.\n\n'
report+='5/10-step predictions use an explicit common frozen-Tracker continuation after step5. Matching-sequence horizon results are separated from H1/common-Physical20-step results. H1 and sequence reward labels are never merged. This does not promote a10-step online algorithm.\n\n'
report+='Reward/XY discrepancy includes physical-model-induced feedback action differences. In particular, latent-model error must not be inferred from XY alone. TD-Actor terminal Q versus truncated Physical continuation has a target mismatch; descriptive delta-error is not a calibrated H1-Q metric.\n\n'
report+='All metrics cluster by scene; all candidate pairs remain dependent. Fixed ordinary origin slots can be near opportunistic risk slots; the full registered cohort is retained, no outcome-based substitution. See audit/origin_spacing_coverage.json.\n\n'
report+='|Label|Real window|Predicted H|Score|Maps|Pair accuracy|CI low|CI high|Regret|\n|---|---:|---:|---|---:|---:|---:|---:|---:|\n'
for r in summaries:report+='| '+' | '.join(str(r.get(k)) for k in ['label','real_window','predicted_horizon','score','maps','pair_accuracy','pair_accuracy_ci95_low','pair_accuracy_ci95_high','top1_regret'])+' |\n'
(target/'SUPPLEMENTAL_DIAGNOSIS.md').write_text(report)
save_json(target/'analysis_manifest.json',dict(split=split,actual_labelled_origins=len(cohort),script_sha256=sha(ROOT/'Experiments/exp3/diagnosis/supplement.sh'),
    expected_labelled_origins=expected,complete=len(cohort)>=expected,original_model_sha256=manifest['checkpoint_sha256'],no_new_training=True,no_online_selection_changes=True,final_pool_model_queries_offline=final_values))
print('SUPPLEMENT COMPLETE',target,flush=True)
PY
