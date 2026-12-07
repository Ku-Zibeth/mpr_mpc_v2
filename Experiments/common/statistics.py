"""Scenario-clustered paired inference, exact binary tests, robustness contrasts."""
from collections import defaultdict
import csv,json
import numpy as np
from scipy.stats import binomtest
from evaluation_statistics import cluster_intervals
from Experiments.common.io import METHODS,RETAINED_HYBRID,save_json,atomic_csv,read_steps

FIELDS={'success':'final_success','native_success':'native_success','crash':'episode_crash',
    'out_of_road':'episode_out_of_road','route_completion':'final_route_completion','reward':'return',
    'safety_cost':'sum_cost','discounted_return':'actual_discounted_return','timeout':'timeout',
    'speed_mps':'mean_ego_speed_mps','duration_s':'duration',
    'route_progress_rate':'route_progress_rate','lateral_rmse_m':'lateral_error_rms',
    'heading_rmse_deg':'heading_error_rms','min_body_clearance_m':'body_clearance_minimum',
    'min_vehicle_clearance_m':'vehicle_clearance_minimum','min_obstacle_clearance_m':'obstacle_clearance_minimum',
    'min_road_clearance_m':'road_clearance_minimum','risk_gap':'mean_planning_execution_risk_gap',
    'unsafe_exposure':'unsafe_exposure','steering_rate_rms':'steering_rate_rms',
    'lateral_jerk_rms':'lateral_jerk_rms','longitudinal_jerk_rms':'longitudinal_jerk_rms',
    'lateral_accel_rms':'lateral_acceleration_rms','planning_ms':'mean_total_planning_ms',
    'over100ms_fraction':'planning_over100ms_fraction','risk_trigger_rate':'mppi_native_search_active_mean',
    'intervention_rate':'mean_mppi_first_action_changed','baseline_retention_rate':'mppi_baseline_selected_mean',
    'wm_active_update_rate':'mppi_wm_elite_applied_active_mean','steering_correction':'mean_mppi_abs_steering_correction'}

def failure_labels(row):
    labels=[]
    if row.get('episode_out_of_road'):labels.append('road_boundary')
    if row.get('collision_vehicle'):labels.append('dynamic_traffic')
    if row.get('collision_object'):labels.append('obstacle')
    if row.get('collision_sidewalk'):labels.append('road_contact')
    return ';'.join(labels) if labels else 'Unclassified'

def fixed_reference_statistics(out,samples,seed,methods=METHODS):
    path=out/'exp2/fixed_reference_metrics.csv'
    if not path.exists():return
    with path.open() as stream:rows=list(csv.DictReader(stream))
    paired=[]
    fields=['common_lateral_error_rms','common_heading_error_rms','common_body_clearance_minimum',
        'common_road_clearance_minimum','common_mean_planning_execution_risk_gap','common_lateral_jerk_rms']
    for window in sorted({int(r['window_steps']) for r in rows}):
        groups={m:{(int(r['scenario']),int(r['origin_step'])):r for r in rows
                   if r['method']==m and int(r['window_steps'])==window} for m in methods}
        diffs=[]
        for key in sorted(set(groups[methods[0]])&set(groups[methods[1]])):
            a,b=(groups[m][key] for m in methods)
            diff=dict(scenario=key[0],origin_step=key[1],window_steps=window)
            for field in fields:
                va=float(a[field]) if a.get(field) else float('nan')
                vb=float(b[field]) if b.get(field) else float('nan')
                diff[field]=vb-va
            diffs.append(diff)
        # Each map contributes one mean: maps with fewer surviving origin
        # slots are not silently downweighted or replaced with invented states.
        maps=sorted({r['scenario'] for r in diffs});maprows=[]
        for scene in maps:
            item=dict(scenario=scene)
            for field in fields:
                x=[r[field] for r in diffs if r['scenario']==scene and np.isfinite(r[field])]
                item[field]=float(np.mean(x)) if x else None
            maprows.append(item)
        if maprows:paired.append(dict(window_steps=window,paired_origins=len(diffs),unique_maps=len(maps),
            **bootstrap_difference(maprows,fields,samples,seed),
            estimand='map-equal mean Ours minus Baseline on common valid windows; early terminations retained',
            limited_map_coverage=len(maps)<30))
        atomic_csv(out/'exp2'/f'fixed_reference_paired_window{window}.csv',diffs)
    save_json(out/'exp2/fixed_reference_statistics.json',paired)

def intervention_analysis(out,episodes,samples,seed,methods=METHODS):
    rows=[]
    def mean(values):
        v=[float(x) for x in values if x is not None and np.isfinite(x)]
        return float(np.mean(v)) if v else None
    for episode in episodes:
        if episode['method']!=methods[1]:continue
        trace=read_steps(out/episode['telemetry_path'])
        for population,steps in [('all_steps',trace),('active_search_steps',[r for r in trace if (r['mppi'].get('native_search_active') or 0)>0])]:
            item={k:episode[k] for k in ['method','scenario','condition','severity','noise_seed']}
            item.update(population=population,steps=len(steps),
                intervention=mean([r['mppi_first_action_changed'] for r in steps]),
                abs_steering_correction=mean([r.get('mppi_abs_steering_correction',abs(r['selected_steering']-r['nominal_steering'])) for r in steps]),
                actual_lateral_rmse=float(np.sqrt(np.mean([r['actual_lateral_tracking_error']**2 for r in steps]))) if steps else None,
                actual_risk_gap=mean([r['planning_execution_risk_gap'] for r in steps]),
                actual_unsafe_exposure=mean([r['execution_geometry_unsafe'] for r in steps]))
            for key in ['baseline_selected','wm_elite_applied','wm_elite_weight_l1','wm_elite_mean_update_l2',
                        'wm_elite_std_update_l2','native_baseline_risk','native_selected_risk',
                        'tracking_cost_baseline','tracking_cost_selected']:
                item[key]=mean([r['mppi'].get(key) for r in steps])
            rows.append(item)
    atomic_csv(out/'exp2/intervention_episodes.csv',rows)
    groups=defaultdict(list)
    for row in rows:groups[row['condition'],row['severity'],row['population']].append(row)
    summaries=[]
    fields=[k for k in rows[0] if k not in ['method','scenario','condition','severity','noise_seed','population','steps']] if rows else []
    for (kind,severity,population),group in groups.items():
        summaries.append(dict(condition=kind,severity=severity,population=population,episodes=len(group),
            unique_maps=len({r['scenario'] for r in group}),steps=sum(r['steps'] for r in group),
            **bootstrap_difference(group,fields,samples,seed)))
    save_json(out/'exp2/intervention_summary.json',summaries)

def number(row,key):
    value=row.get(key)
    return float(value) if value is not None else float('nan')

def mcnemar(a,b):
    rescued=sum(not x and y for x,y in zip(a,b));induced=sum(x and not y for x,y in zip(a,b))
    return dict(both_success=sum(x and y for x,y in zip(a,b)),both_failure=sum(not x and not y for x,y in zip(a,b)),
        rescued=rescued,induced=induced,p_exact=float(binomtest(rescued,rescued+induced,.5).pvalue) if rescued+induced else 1.)

def holm(values):
    order=np.argsort(values);result=np.empty(len(values));last=0.
    for i,index in enumerate(order):last=max(last,min(1.,(len(values)-i)*values[index]));result[index]=last
    return result.tolist()

def bootstrap_difference(rows,fields,samples,seed):
    return cluster_intervals(rows,{k:(k,None) for k in fields},samples=samples,seed=seed)

def analyze(out,protocol):
    rows=[]
    for p in sorted((out/'completed').glob('*/*.json')):
        rows.append(json.loads(p.read_text()))
    if not rows:return
    methods=(METHODS[0],RETAINED_HYBRID) if RETAINED_HYBRID in protocol['methods'] else METHODS
    samples=protocol['bootstrap_samples'];seed=protocol['bootstrap_seed']
    nominal=[r for r in rows if r['condition']=='nominal']
    atomic_csv(out/'exp2/episodes.csv',nominal);atomic_csv(out/'exp5/episodes.csv',rows)
    grouped=defaultdict(list)
    for r in rows:grouped[r['method'],r['condition'],r['severity']].append(r)
    summaries=[]
    for (method,kind,severity),group in sorted(grouped.items()):
        item=dict(method=method,condition=kind,severity=severity,episodes=len(group),unique_scenarios=len({r['scenario'] for r in group}),
                  noise_seeds=','.join(map(str,sorted({r['noise_seed'] for r in group}))))
        item.update(cluster_intervals(group,{k:(v,None) for k,v in FIELDS.items()},samples=samples,seed=seed))
        for name,source in FIELDS.items():
            x=np.array([number(r,source) for r in group]);x=x[np.isfinite(x)]
            item[name+'_median']=float(np.median(x)) if len(x) else None
            item[name+'_std']=float(np.std(x,ddof=1)) if len(x)>1 else None
            for q in [5,95]:item[f'{name}_p{q}']=float(np.percentile(x,q)) if len(x) else None
        timing=[];mtiming=[]
        for r in group:
            with np.load(out/r['trajectory_path']) as data:
                timing.extend(data['total_planning_ms']);mtiming.extend(data['mppi_planning_ms'])
        for prefix,values in [('total',timing),('mppi',mtiming)]:
            v=np.asarray(values);v=v[np.isfinite(v)]
            for q in [50,95,99]:item[f'{prefix}_planning_p{q}_ms']=float(np.percentile(v,q)) if len(v) else None
        summaries.append(item)
    atomic_csv(out/'exp5/summary.csv',summaries);save_json(out/'exp5/summary.json',summaries)
    atomic_csv(out/'exp2/summary.csv',[r for r in summaries if r['condition']=='nominal'])
    comparisons=[];transitions=[]
    conditions=sorted({(r['condition'],r['severity']) for r in rows})
    for kind,severity in conditions:
        a={(r['scenario'],r['noise_seed']):r for r in rows if r['method']==methods[0] and (r['condition'],r['severity'])==(kind,severity)}
        b={(r['scenario'],r['noise_seed']):r for r in rows if r['method']==methods[1] and (r['condition'],r['severity'])==(kind,severity)}
        common=sorted(set(a)&set(b))
        if not common:continue
        differences=[dict(scenario=s,**{name:number(b[s,n],source)-number(a[s,n],source) for name,source in FIELDS.items()}) for s,n in common]
        result=dict(condition=kind,severity=severity,paired_observations=len(common),unique_scenarios=len({s for s,n in common}),
                    **bootstrap_difference(differences,FIELDS,samples,seed))
        # Exact McNemar separately per repeat: repeat branches are NOT maps.
        tests=[]
        for repeat in sorted({n for s,n in common}):
            keys=[k for k in common if k[1]==repeat]
            tests.append(dict(noise_seed=repeat,pairs=len(keys),**mcnemar([bool(a[k]['final_success']) for k in keys],[bool(b[k]['final_success']) for k in keys])))
        result['mcnemar_by_repeat']=tests
        result['rescued']=sum(x['rescued'] for x in tests);result['induced']=sum(x['induced'] for x in tests)
        result['mcnemar_p_exact']=tests[0]['p_exact'] if len(tests)==1 else None
        comparisons.append(result)
        for key in common:
            aa,bb=bool(a[key]['final_success']),bool(b[key]['final_success'])
            category='stable_success' if aa and bb else 'persistent_failure' if not aa and not bb else 'rescued_failure' if bb else 'induced_failure'
            transitions.append(dict(scenario=key[0],noise_seed=key[1],condition=kind,severity=severity,transition=category,
                baseline_success=aa,ours_success=bb,baseline_end=a[key]['end_reason'],ours_end=b[key]['end_reason'],
                baseline_failure_cause=failure_labels(a[key]),ours_failure_cause=failure_labels(b[key]),
                baseline_reference_unsafe_at_first_native_event=a[key].get('reference_unsafe_at_first_native_event'),
                ours_reference_unsafe_at_first_native_event=b[key].get('reference_unsafe_at_first_native_event'),
                baseline_reference_safe_execution_unsafe=a[key].get('reference_safe_execution_unsafe_at_first_native_event'),
                ours_reference_safe_execution_unsafe=b[key].get('reference_safe_execution_unsafe_at_first_native_event'),
                causal_tracking_failure='Unclassified; geometry exposure alone does not establish causation'))
    pvalues=[r['mcnemar_p_exact'] for r in comparisons if r['mcnemar_p_exact'] is not None]
    adjusted=iter(holm(pvalues))
    for r in comparisons:r['mcnemar_p_holm']=next(adjusted) if r['mcnemar_p_exact'] is not None else None
    save_json(out/'exp5/paired_statistics.json',comparisons);atomic_csv(out/'exp5/paired_comparisons.csv',comparisons)
    atomic_csv(out/'exp2/paired_comparisons.csv',[r for r in comparisons if r['condition']=='nominal'])
    atomic_csv(out/'exp5/failure_transition.csv',transitions)
    atomic_csv(out/'exp2/failure_transition.csv',[r for r in transitions if r['condition']=='nominal'])
    robust=[];nom={}
    for r in nominal:nom[r['method'],r['scenario']]=r
    for method,kind,severity in grouped:
        if kind=='nominal':continue
        group=grouped[method,kind,severity];ret=[]
        permap=defaultdict(list)
        for r in group:
            if (method,r['scenario']) in nom:permap[r['scenario']].append(r)
        for scene,g in permap.items():
            p0=float(nom[method,scene]['final_success']);ps=np.mean([r['final_success'] for r in g])
            ret.append(dict(scenario=scene,p0=p0,ps=float(ps),degradation=100*(p0-ps)))
        if not ret:continue
        ci=cluster_intervals(ret,{'degradation_pp':('degradation',None),'success':('ps',None),
            'retention':('ps','p0')},samples=samples,seed=seed)
        p0=np.mean([r['p0'] for r in ret]);ps=np.mean([r['ps'] for r in ret])
        robust.append(dict(method=method,condition=kind,severity=severity,nominal_success=float(p0),**ci))
    gains=[]
    for kind,severity in conditions:
        if kind=='nominal':continue
        diffs=[]
        scenes=sorted({r['scenario'] for r in rows})
        for scene in scenes:
            vals=[]
            for method in methods:
                affected=[r for r in grouped.get((method,kind,severity),[]) if r['scenario']==scene]
                base=nom.get((method,scene))
                vals.append(float(base['final_success'])-np.mean([r['final_success'] for r in affected]) if base and affected else None)
            if None not in vals:diffs.append(dict(scenario=scene,robustness_gain_pp=100*(vals[0]-vals[1])))
        if diffs:gains.append(dict(condition=kind,severity=severity,**bootstrap_difference(diffs,['robustness_gain_pp'],samples,seed)))
    auc=[]
    for method in methods:
        for kind in protocol['perturbations']:
            entries=sorted([r for r in robust if r['method']==method and r['condition']==kind],key=lambda r:r['severity'])
            values=[(0.,1.)]+[(r['severity']/max(protocol['perturbations'][kind]),r['retention']) for r in entries]
            valid=len(entries)==3 and all(y is not None for x,y in values)
            area=sum((b[0]-a[0])*(a[1]+b[1])/2 for a,b in zip(values[:-1],values[1:])) if valid else None
            item=dict(method=method,condition=kind,normalized_retention_auc=area,complete_levels=valid)
            levels=protocol['perturbations'][kind]
            scene_rows=[]
            for scene in sorted({r['scenario'] for r in rows}):
                base=nom.get((method,scene))
                affected=[[r for r in grouped.get((method,kind,level),[]) if r['scenario']==scene] for level in levels[1:]]
                if base and all(affected):
                    y=[float(base['final_success'])]+[float(np.mean([r['final_success'] for r in g])) for g in affected]
                    x=np.array(levels)/max(levels)
                    scene_rows.append(dict(scenario=scene,p0=y[0],auc=float(np.trapz(y,x))))
            if scene_rows and valid:
                item.update(cluster_intervals(scene_rows,{'normalized_retention_auc':('auc','p0')},samples=samples,seed=seed))
            auc.append(item)
    atomic_csv(out/'exp5/robustness_metrics.csv',robust);save_json(out/'exp5/robustness_gain.json',gains);atomic_csv(out/'exp5/robustness_auc.csv',auc)
    fixed_reference_statistics(out,samples,seed,methods)
    intervention_analysis(out,rows,samples,seed,methods)
    return rows,summaries,comparisons
