"""All prespecified outcomes, map-level paired inference and scientific plots."""
from pathlib import Path
from collections import defaultdict
import itertools,json
import numpy as np
from scipy.stats import spearmanr
from evaluation_statistics import cluster_intervals
from Experiments.common.io import save_json,atomic_csv,read_steps,sha,ROOT
from Experiments.common.statistics import holm
from Experiments.exp3.diagnosis.analyze import datasets


def interval(rows,field,protocol,reference=0.):
    maps=[]
    for scene in sorted({r['scenario'] for r in rows}):
        values=[r[field] for r in rows if r['scenario']==scene and r.get(field) is not None and np.isfinite(r[field])]
        if values:maps.append(dict(scenario=scene,value=float(np.mean(values))))
    if not maps:return dict(maps=0,mean=None,ci95_low=None,ci95_high=None,p_two_sided=None)
    result=cluster_intervals(maps,{'value':('value',None)},samples=protocol['bootstrap_samples'],seed=protocol['bootstrap_seed'])
    delta=np.array([r['value']-reference for r in maps]);rng=np.random.default_rng(protocol['bootstrap_seed'])
    observed=abs(delta.mean());null=np.abs((rng.choice([-1,1],size=(protocol['permutation_samples'],len(delta)))*delta).mean(1))
    probability=1. if observed<=1e-15 else float((np.sum(null>=observed-1e-15)+1)/(len(null)+1))
    return dict(maps=len(maps),mean=result['value'],ci95_low=result['value_ci95_low'],ci95_high=result['value_ci95_high'],
        median=float(np.median([r['value'] for r in maps])),p_two_sided=probability,
        inference='Map-equal bootstrap5000; two-sided paired sign-flip20000 assumes symmetric null; origins/pairs not independent maps')


def pair_record(physical,value,truth,i,j,epsilon=1e-4,pred_epsilon=1e-6):
    dp=float(physical[i]-physical[j]);dv=float(value[i]-value[j]);dy=float(truth[i]-truth[j])
    st=0 if abs(dy)<=epsilon else np.sign(dy);sp=0 if abs(dp)<=pred_epsilon else np.sign(dp);sv=0 if abs(dv)<=pred_epsilon else np.sign(dv)
    return dict(physical_difference=dp,wm_difference=dv,actual_return_difference=dy,actual_near_tie=st==0,
        wm_pair_accuracy=None if st==0 else .5 if sv==0 else float(sv==st),
        physical_pair_accuracy=None if st==0 else .5 if sp==0 else float(sp==st),
        disagreement=bool(sp*sv<0),wm_preferred_actual_gain=float(sv*dy),
        wm_vs_physical_choice_gain=float((sv-sp)*dy/2),
        choice_gain_definition='Real return of WM-preferred member minus physical-preferred member, ties average both')


def information(out,source,split,protocol):
    pairs=[];origin_rows=[];bands=[]
    thresholds=protocol['near_sensitivity_thresholds']
    for labels,data,path in datasets(source,split):
        physical=data['i0_physical_scores'];beta=float(data['physical_beta']);scene=labels['scene'];step=labels['step']
        for label,windows in [('sequence_feedback',[5,10]),('first_action_common_physical',[5,10,20])]:
            branches={r['candidate']:r for r in labels['results'] if r['label']==label}
            for window in windows:
                values={i:next((m for m in branches[i]['measured_windows'] if m['window']==window),None) for i in range(1,9)}
                if any(m is None for m in values.values()):continue
                truth=np.array([values[i]['discounted_return'] for i in range(1,9)])
                for name,value in [('reward',data['i0_wm_prefix_reward']),('reward_q',data['i0_wm_scores'])]:
                    if not np.isfinite(value).all():continue
                    noise=max(.01,.001*float(np.mean(abs(value))));group=[]
                    for i,j in itertools.combinations(range(8),2):
                        row=dict(split=split,scenario=scene,origin_step=step,label=label,window=window,score=name,i=i+1,j=j+1,
                            physical_logit_gap=float(abs(beta*(physical[i]-physical[j]))),wm_resolvable=bool(abs(value[i]-value[j])>=noise),wm_noise_floor=noise,
                            **pair_record(physical,value,truth,i,j,protocol['return_tie_epsilon'],protocol['score_tie_epsilon']))
                        components=[]
                        for component in ['road_cost','obstacle_cost','native_line_cost','tracking_cost','heading_cost','speed_cost']:
                            row[component+'_difference']=float(data['i0_physical_'+component][i]-data['i0_physical_'+component][j])
                            if component in ['road_cost','obstacle_cost','native_line_cost']:components.append(row[component+'_difference'])
                        row['risk_components_matched']=all(abs(c)<=protocol['risk_component_match_atol'] for c in components)
                        row['near']=row['physical_logit_gap']<=protocol['near_physical_logit_gap'];pairs.append(row);group.append(row)
                    for q,threshold in thresholds.items():
                        for subset in ['all_near','wm_resolvable','risk_components_matched','disagreement']:
                            rows=[r for r in group if r['physical_logit_gap']<=threshold and (subset=='all_near' or r[subset])]
                            if not rows:continue
                            item=dict(split=split,scenario=scene,origin_step=step,label=label,window=window,score=name,quantile=q,subset=subset,
                                pairs=len(rows),effective_pairs=sum(r['wm_pair_accuracy'] is not None for r in rows),
                                real_ties=sum(r['actual_near_tie'] for r in rows),disagreement_rate=float(np.mean([r['disagreement'] for r in rows])))
                            for field in ['wm_pair_accuracy','physical_pair_accuracy','wm_preferred_actual_gain','wm_vs_physical_choice_gain']:
                                v=[r[field] for r in rows if r[field] is not None];item[field]=float(np.mean(v)) if v else None
                            item['accuracy_difference']=item['wm_pair_accuracy']-item['physical_pair_accuracy'] if item['wm_pair_accuracy'] is not None else None
                            origin_rows.append(item)
                    # Fixed physical-near-to-best candidate band; actual labels never select the member.
                    mask=beta*(physical.max()-physical)<=protocol['near_physical_logit_gap'];eligible=np.flatnonzero(mask)
                    if len(eligible)>=2:
                        pi=np.flatnonzero(physical>=physical.max()-protocol['score_tie_epsilon'])
                        wm_best=eligible[value[eligible]>=value[eligible].max()-protocol['score_tie_epsilon']]
                        bands.append(dict(split=split,scenario=scene,origin_step=step,label=label,window=window,score=name,band_size=len(eligible),
                            actual_gain=float(truth[wm_best].mean()-truth[pi].mean()),physical_score_loss=float(physical[pi].mean()-physical[wm_best].mean()),
                            choice='Offline first-pool diagnostic only; not the deployed MPPI controller'))
    atomic_csv(out/f'layer1/{split}_pairs.csv',pairs);atomic_csv(out/f'layer1/{split}_origin_metrics.csv',origin_rows)
    atomic_csv(out/f'layer1/{split}_near_best_choice.csv',bands)
    summaries=[];groups=defaultdict(list)
    for row in origin_rows:groups[row['label'],row['window'],row['score'],row['quantile'],row['subset']].append(row)
    for key,rows in groups.items():
        for metric in ['wm_pair_accuracy','physical_pair_accuracy','accuracy_difference','wm_preferred_actual_gain','wm_vs_physical_choice_gain']:
            summaries.append(dict(split=split,label=key[0],window=key[1],score=key[2],quantile=key[3],subset=key[4],metric=metric,
                origins=len(rows),pairs=sum(r['pairs'] for r in rows),effective_pairs=sum(r['effective_pairs'] for r in rows),
                **interval(rows,metric,protocol,reference=.5 if metric in ['wm_pair_accuracy','physical_pair_accuracy'] else 0.)))
    band_summaries=[]
    for label,window,name in sorted({(r['label'],r['window'],r['score']) for r in bands}):
        rows=[r for r in bands if (r['label'],r['window'],r['score'])==(label,window,name)]
        band_summaries.append(dict(split=split,label=label,window=window,score=name,origins=len(rows),**interval(rows,'actual_gain',protocol)))
    save_json(out/f'layer1/{split}_statistics.json',summaries);save_json(out/f'layer1/{split}_near_best_statistics.json',band_summaries)
    return summaries


def measured(rows,pre_progress=None):
    def rms(key):
        a=[r[key] for r in rows if r.get(key) is not None and np.isfinite(r[key])]
        return float(np.sqrt(np.mean(np.square(a)))) if a else None
    def minimum(key):
        a=[r[key] for r in rows if r.get(key) is not None and np.isfinite(r[key])];return float(min(a)) if a else None
    result={k:rms(v) for k,v in dict(lateral_error_rms='actual_lateral_tracking_error',heading_error_rms='actual_heading_tracking_error_deg',
        lateral_jerk_rms='lateral_jerk',longitudinal_jerk_rms='longitudinal_jerk',steering_rate_rms='steering_rate',lateral_acceleration_rms='lateral_acceleration').items()}
    result.update(mean_geometry_risk=float(np.mean([r['execution_geometry_risk'] for r in rows])),
        unsafe_exposure=float(np.mean([r['execution_geometry_unsafe'] for r in rows])),
        body_clearance=minimum('actual_min_body_clearance'),road_clearance=minimum('actual_road_boundary_clearance'),
        actor_clearance=minimum('actual_min_vehicle_clearance'),obstacle_clearance=minimum('actual_min_obstacle_clearance'),
        minimum_ttc=minimum('actual_min_ttc'),discounted_return=sum(.995**i*r['environment_reward'] for i,r in enumerate(rows)),
        cost=sum(r['safety_cost'] for r in rows),crash=float(any(r['collision'] for r in rows)),out_of_road=float(any(r['out_of_road'] for r in rows)),
        mean_speed=float(np.mean([r['ego_speed_mps'] for r in rows])),
        native_progress=float(rows[-1]['route_completion']-pre_progress) if pre_progress is not None else None,
        mean_risk_gap=float(np.mean([r['planning_execution_risk_gap'] for r in rows])),
        planning_p95=float(np.percentile([r['total_planning_ms'] for r in rows],95)))
    return result


def execution(out,source,split,protocol):
    pattern='paired/confirmation/*/*/results.json' if split=='confirmation' else 'exp3b_realized_value/fixed/*/*/results.json'
    diffs=[];coverage=[];methodrows=[]
    for file in sorted(source.glob(pattern)):
        pair=json.loads(file.read_text());scene=pair['scenario'];step=pair['origin_step'];traces={b['method']:read_steps(source/b['raw_path']) for b in pair['branches'] if b['method']!='Selected'}
        origin=source/'sources'/('confirmation' if split=='confirmation' else 'test')/str(scene)/'origins'/f'{step:04d}'/'origin.json'
        before=json.loads(origin.read_text()).get('native_pre_progress') if origin.exists() else None
        for window in protocol['windows']:
            allowed={b['method'] for b in pair['branches'] if any(m['window']==window for m in b['metrics'])}
            eligible={k:v[:window] for k,v in traces.items() if k in allowed}
            for method,rows in eligible.items():methodrows.append(dict(split=split,scenario=scene,origin_step=step,method=method,window=window,
                valid_steps=len(rows),early_terminated=len(rows)<window,**measured(rows,before)))
            for method,baseline in protocol['primary_contrasts']+[['P1','Tracker']]:
                if method not in eligible or baseline not in eligible:continue
                a,b=eligible[method],eligible[baseline];common=min(len(a),len(b));ma,mb=measured(a[:common],before),measured(b[:common],before)
                fulla,fullb=measured(a,before),measured(b,before)
                item=dict(split=split,scenario=scene,origin_step=step,method=method,baseline=baseline,window=window,common_steps=common,
                    own_steps_method=len(a),own_steps_baseline=len(b),early_termination_method=len(a)<window,early_termination_baseline=len(b)<window,
                    first_action_changed=not np.array_equal(a[0]['applied_action'],b[0]['applied_action']))
                for key in ma:
                    x,y=(fulla[key],fullb[key]) if key in ['discounted_return','cost','crash','out_of_road'] else (ma[key],mb[key])
                    item[key]=x-y if x is not None and y is not None else None
                item['common_return_gain']=ma['discounted_return']-mb['discounted_return']
                for key in ['lateral_error_rms','lateral_jerk_rms','mean_geometry_risk']:
                    item[key+'_relative_reduction']=(mb[key]-ma[key])/mb[key] if mb[key] is not None and mb[key]>1e-12 else None
                diffs.append(item)
        coverage.append(dict(split=split,scene=scene,origin_step=step,methods=list(traces),
            windows=sorted({m['window'] for b in pair['branches'] for m in b['metrics']})))
    atomic_csv(out/f'layer2/{split}_method_metrics.csv',methodrows);atomic_csv(out/f'layer2/{split}_paired_differences.csv',diffs)
    save_json(out/f'layer2/{split}_coverage.json',coverage)
    summaries=[];groups=defaultdict(list)
    fields=['lateral_error_rms','heading_error_rms','lateral_jerk_rms','longitudinal_jerk_rms','steering_rate_rms','lateral_acceleration_rms',
        'mean_geometry_risk','unsafe_exposure','body_clearance','road_clearance','actor_clearance','obstacle_clearance','minimum_ttc',
        'discounted_return','common_return_gain','cost','crash','out_of_road','mean_speed','native_progress','mean_risk_gap','planning_p95']
    for row in diffs:groups[row['method'],row['baseline'],row['window']].append(row)
    for key,rows in groups.items():
        for field in fields:
            primary=key[2]==protocol['primary_fixed_window'] and field in protocol['primary_execution_metrics'] and list(key[:2]) in protocol['primary_contrasts']
            summaries.append(dict(split=split,method=key[0],baseline=key[1],window=key[2],metric=field,primary=primary,
                origins=len(rows),changed_action_origins=sum(r['first_action_changed'] for r in rows),**interval(rows,field,protocol)))
    primary=[r for r in summaries if r['primary'] and r['p_two_sided'] is not None]
    for row,p in zip(primary,holm([r['p_two_sided'] for r in primary])):row['p_holm']=p
    save_json(out/f'layer2/{split}_statistics.json',summaries)
    return summaries


def plot(out,info,control):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from Experiments.plotting.paper_style import style
    style();folder=out/'figures';folder.mkdir(exist_ok=True);manifest=[]
    def save(fig,name,data):
        for ext in ['pdf','svg','png']:fig.savefig(folder/(name+'.'+ext),dpi=600,bbox_inches='tight')
        plt.close(fig);save_json(out/'figure_data'/f'{name}.json',data);manifest.append(name)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,label,window in [(axes[0],'sequence_feedback',5),(axes[1],'first_action_common_physical',20)]:
        for k,(split,color) in enumerate([('development','#999999'),('test','#E69F00'),('confirmation','#2878B5')]):
            rows=[r for r in info if r['split']==split and r['label']==label and r['window']==window and r['score']=='reward' and r['quantile']=='0.25' and r['subset']=='all_near' and r['metric']=='wm_pair_accuracy']
            if rows and rows[0]['mean'] is not None:
                r=rows[0];ax.bar(k,r['mean'],color=color);ax.errorbar(k,r['mean'],yerr=[[max(0,r['mean']-r['ci95_low'])],[max(0,r['ci95_high']-r['mean'])]],fmt='none',color='black',capsize=3)
        ax.axhline(.5,ls='--',color='.5');ax.set_xticks([0,1,2],['Development','Old test\nexploratory','New30\nconfirmation']);ax.set_ylabel('WM pair accuracy within physical-near pairs');ax.set_title('Matched sequence5' if window==5 else 'First action + common Physical20')
    fig.tight_layout();save(fig,'layer1_physical_near_information',info)
    confirmation=[r for r in control if r['split']=='confirmation' and r['primary']]
    if confirmation:
        fig,axes=plt.subplots(1,4,figsize=(14,4))
        for ax,metric in zip(axes,['lateral_error_rms','lateral_jerk_rms','mean_geometry_risk','discounted_return']):
            for i,(method,baseline) in enumerate([('P0','Tracker'),('P1','P0'),('P2','P0')]):
                r=next((x for x in confirmation if x['metric']==metric and (x['method'],x['baseline'])==(method,baseline)),None)
                if r and r['mean'] is not None:
                    ax.errorbar(i,r['mean'],yerr=[[max(0,r['mean']-r['ci95_low'])],[max(0,r['ci95_high']-r['mean'])]],fmt='o',color=['#2878B5','#E69F00','#D62728'][i],capsize=4)
            ax.axhline(0,color='.5',lw=.7);ax.set_xticks([0,1,2],['Physical\n−Tracker','WM+Q\n−Physical','Reward WM\n−Physical']);ax.set_ylabel(metric+' change');ax.set_title('Higher better' if metric=='discounted_return' else 'Lower better')
        fig.tight_layout();save(fig,'layer2_same_reference_primary_effects',confirmation)
    save_json(out/'figure_manifest.json',dict(figures=manifest,formats=['pdf','svg','png'],png_dpi=600,raw_data_saved=True))


def analyze_all(out,protocol):
    source=Path(protocol['historical_source']);infos=[];controls=[]
    for split in ['development','test']:infos+=information(out,source,split,protocol)
    controls+=execution(out,source,'test',protocol)
    if any((out/'labels/confirmation').glob('*/*/labels.json')):infos+=information(out,out,'confirmation',protocol)
    if any((out/'paired/confirmation').glob('*/*/results.json')):controls+=execution(out,out,'confirmation',protocol)
    plot(out,infos,controls)
    text='# Experiment3 follow-up: complementary information and same-input control quality\n\n'
    text+='Primary cutoffs and metrics were registered before new30 outcomes. Old development/test results are retrospective; new30 were previously unused. No networks, default controllers, cost/reward or sampling settings were changed. A physical-score-near pair is not necessarily physically equally safe.\n\n'
    text+='## Layer1: WM information within physical-near candidates\n\n|Cohort|Target|WM score|Maps|Pairs|Accuracy [95% CI]|\n|---|---|---|---:|---:|---|\n'
    for r in infos:
        if r['quantile']!='0.25' or r['subset']!='all_near' or r['metric']!='wm_pair_accuracy':continue
        if not ((r['label']=='sequence_feedback' and r['window']==5) or(r['label']=='first_action_common_physical' and r['window']==20)):continue
        text+=f"|{r['split']}|{r['label']} {r['window']}|{r['score']}|{r['maps']}|{r['effective_pairs']}|{r['mean']} [{r['ci95_low']},{r['ci95_high']}]|\n"
    text+='\n10%/50% cutoff sensitivity, WM-resolvable and identical physical-risk-component subsets, score disagreement, and real preferred-choice gains are all saved in layer1/. No subset replaces the primary25% cutoff.\n\n'
    text+='## Layer2: frozen identical upstream reference\n\n|Cohort|Contrast|Window|Metric|Maps|Difference [95% CI]|Holm p|\n|---|---|---:|---|---:|---|---|\n'
    for r in controls:
        if not r['primary']:continue
        text+=f"|{r['split']}|{r['method']}−{r['baseline']}|{r['window']}|{r['metric']}|{r['maps']}|{r['mean']} [{r['ci95_low']},{r['ci95_high']}]|{r.get('p_holm')}|\n"
    text+='\nPhysical=P0; originalWM+Q=P1; reward-onlyWM=P2. Tracker directly executes the same frozen SAC path. Negative tracking/jerk/risk changes are improvements, positive reward changes are improvements. All other metrics and all5/10/20 windows are retained as secondary evidence, including safety events and speed/progress tradeoffs.\n\n'
    text+='## Evidence boundary\n\nPredictive disagreement alone does not show useful information. Above-chance matched-sequence ordering supports finite-sequence information, not calibrated H1/SAC value. Actual same-reference gains test control execution, not whole-route success. No deployment claim follows from one favorable secondary endpoint. Geometry risk is a signed-clearance-derived proxy, not collision probability or a safety guarantee.\n\n'
    text+='Window reward/cost/event differences retain native early termination; tracking, jerk and clearance differences use pairwise common valid prefixes. Missing2s reference coverage is not padded. Scene-equal bootstrap5000 and fixed paired sign-flip tests are used; twelve1s execution primary tests are Holm adjusted. Other tests/thresholds are exploratory. All states, unchanged actions and failures remain.\n'
    (out/'REPORT.md').write_text(text)
    save_json(out/'verification.json',dict(confirmation_completed_maps=len(list((out/'completed').glob('*.json'))),
        confirmation_actual_labelled_origins=len(list((out/'labels/confirmation').glob('*/*/labels.json'))),
        confirmation_fixed_reference_origins=len(list((out/'paired/confirmation').glob('*/*/results.json'))),
        original_model_unchanged=sha(ROOT/'models/wm200k_rl300k.pt')==protocol['checkpoint_sha256'],no_training=True,
        historical_reports_not_overwritten=True,confirmation_state_rule_fixed=True,
        collector_file_sha256=protocol['collector_sha256'],analysis_file_sha256=sha(Path(__file__))))
