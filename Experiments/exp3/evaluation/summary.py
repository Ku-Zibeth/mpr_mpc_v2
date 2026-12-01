import json
from collections import defaultdict
import numpy as np
from evaluation_statistics import cluster_intervals
from Experiments.common.io import ROOT,save_json,atomic_csv
from Experiments.common.statistics import mcnemar,holm


FIELDS=['final_success','episode_crash','episode_out_of_road','actual_discounted_return','return','sum_cost',
    'final_route_completion','lateral_error_rms','heading_error_rms','body_clearance_minimum','lateral_jerk_rms',
    'steering_rate_rms','mean_planning_execution_risk_gap','total_planning_p50_ms','total_planning_p95_ms','total_planning_p99_ms',
    'mppi_p50_ms','mppi_p95_ms','mppi_p99_ms','planning_over100ms_fraction']


def episode_rows(out,split):
    rows=[]
    for p in (out/'sources'/split).glob('*/episode.json'):
        r=json.loads(p.read_text());rows.append(dict(r,method='P0',source_path=str(p.relative_to(out))))
    for p in (out/'closed'/split).glob('*/*/episode.json'):
        r=json.loads(p.read_text());rows.append(dict(r,method=p.parent.parent.name,source_path=str(p.relative_to(out))))
    return rows


def paired(rows,baseline='P0',samples=5000,seed=20261130):
    result=[];base={r['scenario']:r for r in rows if r['method']==baseline}
    for method in sorted({r['method'] for r in rows}-{baseline}):
        other={r['scenario']:r for r in rows if r['method']==method};ids=sorted(set(base)&set(other));diff=[]
        for scene in ids:
            row=dict(scenario=scene)
            for key in FIELDS:
                a,b=base[scene].get(key),other[scene].get(key)
                row[key]=float(b)-float(a) if a is not None and b is not None else None
            diff.append(row)
        if diff:result.append(dict(method=method,maps=len(ids),**cluster_intervals(diff,{k:(k,None) for k in FIELDS},samples=samples,seed=seed),
            **mcnemar([bool(base[s]['final_success']) for s in ids],[bool(other[s]['final_success']) for s in ids])))
    for r,p in zip(result,holm([r['p_exact'] for r in result])):r['p_holm']=p
    return result


def screen_development(out,manifest,candidates):
    rows=episode_rows(out,'development');compare=paired(rows)
    atomic_csv(out/'phase2_selection/development_results.csv',rows)
    save_json(out/'phase2_selection/development_comparisons.json',compare)
    retained={}
    for r in compare:
        if r['method'] in candidates and r['episode_crash']<=0 and r['episode_out_of_road']<=0 and r['sum_cost']<=0 and r['actual_discounted_return']>0:
            retained[r['method']]=candidates[r['method']]
    return dict(list(retained.items())[:3])


def choose_validation(out,manifest,candidates):
    rows=episode_rows(out,'validation');compare=paired(rows);rule=manifest['protocol']['selection']
    atomic_csv(out/'phase2_selection/validation_results.csv',rows);save_json(out/'phase2_selection/validation_comparisons.json',compare)
    eligible=[r for r in compare if r['method'] in candidates and r['episode_crash']<=rule['maximum_collision_rate_increase']
        and r['episode_out_of_road']<=rule['maximum_offroad_rate_increase'] and r['sum_cost']<=rule['maximum_mean_cost_increase']
        and r['final_success']>=rule['target_strict_success_gain'] and r['actual_discounted_return']>0]
    eligible.sort(key=lambda r:(-r['final_success'],-r['actual_discounted_return'],r['total_planning_p95_ms']))
    if eligible:return candidates[eligible[0]['method']],'Validated point estimates met preregistered safety, +3pp strict success and positive actual-return screens; confidence intervals still reported.'
    return dict(manifest['protocol']['methods']['P0'],id='P0',reliable=False),'No new candidate met validation criteria; lock Physical, do not retune on validation/test.'


def summarize_all(out,manifest):
    protocol=manifest['protocol'];samples=protocol['bootstrap_samples'];seed=protocol['bootstrap_seed']
    allrows=[];statistics=[];comparisons=[]
    for split in ['development','validation','test','regression']:
        rows=episode_rows(out,split)
        old=out/'regression/reused_controls.json'
        if split=='regression' and old.exists():rows.extend(dict(r['row'],method=r['method'],source_path=r['source_path'],historical_reuse=True) for r in json.loads(old.read_text()))
        lock=out/'phase2_selection/selected_hybrid.json'
        if split in ('test','regression') and lock.exists() and json.loads(lock.read_text())['options'].get('id','P0')=='P0':
            rows.extend(dict(r,method='Selected',identical_algorithm_alias='P0; not a new independent observation') for r in list(rows) if r['method']=='P0')
        for method in sorted({r['method'] for r in rows}):
            group=[r for r in rows if r['method']==method]
            statistics.append(dict(split=split,method=method,episodes=len(group),unique_maps=len({r['scenario'] for r in group}),
                **cluster_intervals(group,{k:(k,None) for k in FIELDS},samples=samples,seed=seed)))
        comparisons.extend(dict(r,split=split) for r in paired(rows,samples=samples,seed=seed));allrows.extend(dict(r,split=split) for r in rows)
    atomic_csv(out/'exp3b_realized_value/full_episodes.csv',allrows);atomic_csv(out/'exp3b_realized_value/summary.csv',statistics)
    save_json(out/'exp3b_realized_value/full_paired_statistics.json',comparisons)
    transitions=[]
    for split in ['test','regression']:
        base={r['scenario']:r for r in allrows if r['split']==split and r['method']=='P0'}
        for r in allrows:
            if r['split']!=split or r['method']=='P0' or r['scenario'] not in base:continue
            a=bool(base[r['scenario']]['final_success']);b=bool(r['final_success'])
            category='stable_success' if a and b else 'persistent_failure' if not a and not b else 'rescued_failure' if b else 'induced_failure'
            transitions.append(dict(split=split,scenario=r['scenario'],method=r['method'],transition=category,
                cause='road_boundary' if r['episode_out_of_road'] else 'native_collision_unspecified' if r['episode_crash'] else 'Unclassified',
                causal_tracking_attribution='Unclassified unless additional verified native geometry evidence exists'))
    atomic_csv(out/'exp3b_realized_value/failure_transition.csv',transitions)
    local=[]
    for kind in ['h1','fixed']:
        for p in (out/'exp3b_realized_value'/kind).glob('*/*/results.json'):
            obj=json.loads(p.read_text());branches=obj['branches'];base=next(r for r in branches if r['method']=='P0')
            for b in branches:
                for m in b['metrics']:
                    ref=next((r for r in base['metrics'] if r['window']==m['window']),None)
                    if not ref:continue
                    local.append(dict(scenario=obj['scenario'],origin_step=obj['origin_step'],kind=kind,method=b['method'],
                        window=m['window'],valid_steps=m['valid_steps'],early_terminated=m['early_terminated'],
                        return_gain=m['discounted_return']-ref['discounted_return'],cost_gain=m['cost']-ref['cost'],
                        common_return_gain=m['common_discounted_return']-ref['common_discounted_return'],
                        lateral_rmse_gain=m['lateral_error_rms']-ref['lateral_error_rms'],
                        first_action_changed=not np.array_equal(b['first_action'],base['first_action']),
                        crash=m['crash'],out_of_road=m['out_of_road'],raw_path=b['raw_path']))
    atomic_csv(out/'exp3b_realized_value/paired_value_results.csv',local)
    localstats=[];grouped=defaultdict(list)
    for r in local:grouped[r['kind'],r['method'],r['window']].append(r)
    for key,group in grouped.items():
        for population,subset in [('all_states',group),('changed_first_action',[r for r in group if r['first_action_changed']])]:
            if subset:localstats.append(dict(kind=key[0],method=key[1],window=key[2],population=population,states=len(subset),maps=len({r['scenario'] for r in subset}),
                **cluster_intervals(subset,{k:(k,None) for k in ['return_gain','cost_gain','common_return_gain','lateral_rmse_gain','early_terminated']},samples=samples,seed=seed)))
    save_json(out/'exp3b_realized_value/paired_value_statistics.json',localstats)
    rankings=out/'phase1_diagnosis/ranking_statistics.json';rank=json.loads(rankings.read_text()) if rankings.exists() else []
    source_count=len(list((out/'sources/development').glob('*/episode.json')));label_count=len(list((out/'labels/development').glob('*/*/labels.json')))
    selected=json.loads((out/'phase2_selection/selected_hybrid.json').read_text()) if (out/'phase2_selection/selected_hybrid.json').exists() else None
    report=f'''# Experiment 3: Cross-space predictive value coordination\n\n## Execution status and evidence boundary\n\nDevelopment full source episodes: {source_count}/{len(manifest['splits']['development'])}; actual-labelled origins: {label_count}/{protocol['development_label_states']}. Completed unique full-episode records (including explicitly marked historical reuse/identical-policy aliases): {len(allrows)}. No missing experiments or rows are fabricated. Read status.json for current stage/errors.\n\nFrozen model SHA256 `{manifest['checkpoint_sha256']}`; original planner/WM/SAC/Lattice/Tracker/profile unchanged. New code is opt-in under exp3 only.\n\n## Historical audit\n\nSee INITIAL_AUDIT.md: historical Physical90%, full-Q Hybrid90%, reward-only lambda.5 89%. These maps are regression, not independent test.\n\n## Real within-state candidate ranking\n\n|Score|Label|Window|Maps|Origins|Pair accuracy|CI low|CI high|Top1 regret|\n|---|---|---:|---:|---:|---:|---:|---:|---:|\n'''
    for r in rank:
        if r['subset']!='all':continue
        report+='| '+' | '.join(str(r.get(k)) for k in ['score','label','window','unique_maps','origins','pair_accuracy','pair_accuracy_ci95_low','pair_accuracy_ci95_high','top1_regret'])+' |\n'
    report+='\n## Selected opt-in mechanism\n\n'+json.dumps(selected,indent=2)+'\n\nForm: physical logits remain beta*(S-maxS); calibrated value A=clip((V-V_physical_best)/sV,-2,2). Adaptive effective weight is .5*clip((std(V)-error_floor)/sV,0,1), with physical proximity exp(-(J-Jbest)/tau). Development scales and gates are frozen before validation/test. H3/H4 are not promoted without measured physical admission tolerances. Subtracting the common reference alone is not claimed to change softmax rankings.\n'
    report+='\n## Completed closed-loop results\n\n|Split|Method|N|Strict success|Crash|OOR|Return|Safety cost|\n|---|---|---:|---:|---:|---:|---:|---:|\n'
    for r in statistics:report+='| '+' | '.join(str(r.get(k)) for k in ['split','method','episodes','final_success','episode_crash','episode_out_of_road','return','sum_cost'])+' |\n'
    report+='\n## Scientific interpretation\n\nRanking disagreement is information difference, not evidence of useful complementarity. Five-step feedback labels and first-action/common-Physical continuation labels stay separate. Later-iteration predictions without actual labels are not reported as real-return accuracy. True candidate control/state discrepancies include physical prediction and feedback response errors; latent distance is not vehicle displacement. Terminal Q follows TD-MPC2 actor, not Lattice+SAC, so absolute-value calibration is not proof of policy alignment. A failed development/validation gate preserves Physical and stops further tuning; independent and historical comparisons remain fixed negative/mechanism tests.\n\nA selected alias of P0 is exact algorithm identity, not a third independent trial. The primary 2-second effect includes unchanged first actions with zero effect; changed-action subsets are descriptive secondary analyses. Native early termination/rewards are retained, and common-valid-window results are separate.\n\n## Limitations and computational accounting\n\nAt least100 risk states and30 test maps are required before a complete held-out claim. All bootstrap resamples entire maps (5000), not individual candidate pairs. Three-Q/Reward variants are finite preregistered comparisons, no training. Unobserved/deleted historical maps cannot be audited; registry independence is scoped accordingly.\n\nExisting Exp2/5 is left running; overlapping CPU/GPU use is logged. Reported latencies are not uncontended hardware benchmarks and cannot establish100ms deadline compliance. Offline audits/replay costs are excluded from online planner intervals. Real body/road distances follow the audited Exp2 definitions and their approximation limitations.\n\n## Paper paragraph (evidence-dependent)\n\n'
    test=[r for r in statistics if r['split']=='test']
    if not test:report+='The preregistered study is in progress. The available measurements do not yet establish that shared world-model values improve independent closed-loop driving. No positive Shared Predictive Value claim can be made before the real candidate labels, locked selection, and held-out comparisons are complete.\n'
    else:
        report+='We evaluated the locked configurations on a preregistered held-out cohort, with paired initial states and a common frozen continuation policy. Candidate ranking was assessed within decision states and uncertainty was clustered by scene. The tables above report realized returns and safety events; ranking disagreement alone was not interpreted as beneficial coordination. Any Physical alias denotes an identical controller and is not counted as an additional independent trial. The observed estimates and confidence intervals, rather than predicted values, determine whether the shared-value hypothesis is supported.\n'
    report+='\n## Artifacts\n\nRaw candidates/origin states: sources/<split>/<scene>/origins; actual sequence/H1 labels: labels; locked method: phase2_selection; real paired B1/B2 branches: exp3b_realized_value; full episodes: sources and closed; historical references: regression. Plot data and PDF/SVG/600dpi PNG files live in figures. No checkpoint overwritten, no training, no commit/push.\n'
    (out/'FINAL_REPORT.md').write_text(report)
    if rank:(out/'phase1_diagnosis/PHASE1_DIAGNOSIS.md').write_text(report.split('## Selected opt-in mechanism')[0])
    return statistics,localstats
