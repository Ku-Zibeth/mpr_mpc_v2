"""All paper figures rebuild from measured saved records; no simulator calls."""
from pathlib import Path
import csv,json
import numpy as np
import matplotlib.pyplot as plt
from Experiments.common.io import METHODS,RETAINED_HYBRID,ROOT,read_steps,save_json,atomic_csv,sha
from Experiments.plotting.paper_style import COLORS,LABELS,style,save
from Experiments.plotting.road_renderer import road,inset,actor_patch

def read_csv(path):
    if not path.exists():return []
    with path.open() as f:return list(csv.DictReader(f))

def val(row,key):
    value=row.get(key)
    try:return float(value) if value is not None and value!='' else np.nan
    except (TypeError,ValueError):return np.nan

def plot_all(out,manifest):
    methods=(METHODS[0],RETAINED_HYBRID) if RETAINED_HYBRID in manifest["methods"] else METHODS
    style()
    episodes=[json.loads(p.read_text()) for p in sorted((out/'completed').glob('*/*.json'))]
    if not episodes:raise RuntimeError('No executed episodes; refusing to fabricate figures')
    technical=manifest['smoke'] or len({r['scenario'] for r in episodes})<30
    nominal=[r for r in episodes if r['condition']=='nominal'];summaries=json.loads((out/'exp5/summary.json').read_text())
    lookup={(r['method'],r['scenario'],r['condition'],r['severity'],r['noise_seed']):r for r in episodes}
    figures=[];figure_data=out/'figure_data';figure_data.mkdir(exist_ok=True)
    def done(fig,path,data):
        save(fig,path,technical=technical);save_json(figure_data/(path.name+'.json'),data);figures.append(str(path.relative_to(out)))
    def load_geometry(row):return json.loads((out/row['road_geometry_path']).read_text())
    def xy(row):
        with np.load(out/row['trajectory_path']) as a:return a['positions'].copy()
    paired_scenes=[s for s in manifest['scenarios'] if all((m,s,'nominal',0.,1) in lookup for m in methods)]
    # Every available complete paired map; no best-case screening.
    for scene in paired_scenes:
        rs=[lookup[m,scene,'nominal',0.,1] for m in methods];geo=load_geometry(rs[0]);fig,ax=plt.subplots(figsize=(8,6))
        road(ax,geo);traces=[];data={}
        for r in rs:
            p=xy(r);m=r['method'];traces.append((p,COLORS[m],LABELS[m]));data[m]=p.tolist()
            ax.plot(p[:,0],p[:,1],color=COLORS[m],label=LABELS[m],zorder=4)
            ax.scatter(*p[0],color='green',s=28,zorder=5)
            ax.scatter(*p[-1],color=COLORS[m],marker='*' if r['final_success'] else 'X',s=60,zorder=5)
        base=traces[0][0]
        for fraction,bounds in zip([.2,.5,.8],[[.02,.67,.24,.25],[.38,.67,.24,.25],[.74,.67,.24,.25]]):
            inset(ax,geo,traces,base[min(int(fraction*len(base)),len(base)-1)],bounds)
        allxy=np.concatenate([x[0] for x in traces]);ax.update_datalim(allxy);ax.autoscale_view()
        ax.legend(loc='lower left');ax.set_title(f'Figure 1: closed-loop executed trajectories — scene {scene}')
        done(fig,out/'exp2/figures'/f'figure1_scene_{scene}',data)
    # Predefined outcome strata followed by scenario order, not performance sorting.
    transitions=read_csv(out/'exp2/failure_transition.csv');chosen=[]
    for category in ['stable_success','persistent_failure','rescued_failure','induced_failure']:
        candidate=next((int(r['scenario']) for r in transitions if r['transition']==category),None)
        if candidate is not None and candidate not in chosen:chosen.append(candidate)
    chosen=(chosen+[s for s in paired_scenes if s not in chosen])[:8]
    save_json(out/'exp2/paper_case_selection.json',dict(rule=manifest['protocol']['paper_cases']['selection'],scenes=chosen,
        available_outcome_strata=sorted({r['transition'] for r in transitions})))
    for scene in chosen:
        pair=[lookup[m,scene,'nominal',0.,1] for m in methods];traces=[read_steps(out/r['telemetry_path']) for r in pair]
        keys=['actual_lateral_tracking_error','actual_heading_tracking_error_deg','actual_min_obstacle_clearance',
              'actual_road_boundary_clearance','planning_execution_risk_gap','selected_steering','steering_rate','lateral_jerk']
        labels=['Lateral error (m)','Heading error (deg)','Obstacle clearance (m)','Road clearance (m)',
                'Risk gap','Steering command','Steering rate (1/s)','Lateral jerk (m/s³)']
        fig,axes=plt.subplots(4,2,figsize=(10,10))
        for ax,key,label in zip(axes.flat,keys,labels):
            for method,trace in zip(methods,traces):
                ax.plot([r['post_time'] for r in trace],[np.nan if r.get(key) is None else r[key] for r in trace],color=COLORS[method],label=LABELS[method])
            for r in traces[1]:
                if r['mppi_first_action_changed']:ax.axvspan(r['pre_time'],r['post_time'],color=COLORS[methods[1]],alpha=.05,lw=0)
            ax.set_ylabel(label);ax.set_xlabel('Simulation time (s)')
        axes[0,0].legend(fontsize=8);fig.tight_layout();done(fig,out/'exp2/figures'/f'figure3_scene_{scene}',dict(keys=keys,raw=[r['telemetry_path'] for r in pair]))
    # Fixed-reference true paired execution, with real body/time snapshots.
    pairs=sorted((out/'exp2/fixed_reference_pairs').glob('*/pair.json'))
    for pairfile in pairs[:8]:
        pair=json.loads(pairfile.read_text());fig,axes=plt.subplots(1,2,figsize=(10,4));ref=np.asarray(pair['fixed_reference']['xy']);data={}
        for ax,method in zip(axes,methods):
            directory=pairfile.parent;trace=read_steps(directory/(method+'.jsonl.gz'))
            geo=json.loads((directory/(method+'_road.json')).read_text());road(ax,geo)
            ax.plot(ref[:,0],ref[:,1],ls='--',color='.5',label='Frozen SAC reference')
            points=np.asarray([[trace[0]['pre']['x'],trace[0]['pre']['y']]]+[[r['ego_x'],r['ego_y']] for r in trace])
            ax.plot(points[:,0],points[:,1],color=COLORS[method],label=LABELS[method]);data[method]=points.tolist()
            for pose_index,target in enumerate([0.,.2,.5]):
                if target>len(trace)*.1+1e-8:continue
                state=trace[0]['pre'] if target==0 else trace[int(round(target/.1))-1]['post']
                actor_patch(ax,state|dict(shape='obb'),color=COLORS[method],alpha=.35)
                ax.annotate(f't={target:.1f}s',(state['x'],state['y']),xytext=(0,12+pose_index*12),
                    textcoords='offset points',fontsize=7,arrowprops=dict(arrowstyle='-',lw=.5,color='.4'))
                actors=pair['checks'][method].get('initial_actors',[]) if target==0 else trace[int(round(target/.1))-1]['actors']
                for actor in actors:
                    if actor['kind']=='vehicle':actor_patch(ax,actor,color='.3',alpha=.15)
            center=points[0];ax.set_xlim(center[0]-12,center[0]+18);ax.set_ylim(center[1]-12,center[1]+18)
            ax.text(.02,.98,f"Actual min body clearance: {min(r['actual_min_body_clearance'] for r in trace):.3f} m",transform=ax.transAxes,va='top',fontsize=7)
            ax.set_title(LABELS[method]);ax.legend(fontsize=7)
        fig.tight_layout();done(fig,out/'exp2/figures'/f'figure2_origin_{pairfile.parent.name}',data)
    # Episode-level distributions: time steps are not treated as samples.
    fields=['lateral_error_rms','heading_error_rms','body_clearance_minimum','mean_planning_execution_risk_gap','lateral_jerk_rms']
    fig,axes=plt.subplots(1,5,figsize=(13,3.5))
    units=['Lateral RMSE (m)','Heading RMSE (deg)','Min body clearance (m)','Risk gap (dimensionless)','Lateral jerk RMS (m/s³)']
    for ax,key,label in zip(axes,fields,units):
        arrays=[np.array([val(r,key) for r in nominal if r['method']==m]) for m in methods]
        arrays=[v[np.isfinite(v)] for v in arrays]
        bp=ax.boxplot([v if len(v) else [np.nan] for v in arrays],patch_artist=True,tick_labels=['Baseline','Ours'])
        for patch,m in zip(bp['boxes'],methods):patch.set_facecolor(COLORS[m]);patch.set_alpha(.4)
        ax.set_title(label.replace(' (','\n('),fontsize=8)
    fig.tight_layout();done(fig,out/'exp2/figures/figure4_execution_statistics',dict(fields=fields,unit='episode'))
    diagnostic=json.loads((out/'exp2/intervention_summary.json').read_text())
    ours=[r for r in diagnostic if r['condition']=='nominal']
    if ours:
        fig,axes=plt.subplots(2,2,figsize=(10,7));x=np.arange(3)
        for j,r in enumerate(ours):
            label=r['population'].replace('_',' ');offset=(j-.5)*.3
            axes[0,0].bar(x+offset,[100*val(r,k) for k in ['intervention','baseline_selected','wm_elite_applied']],width=.3,label=label)
            axes[0,1].bar(j,val(r,'abs_steering_correction'),label=label)
            axes[1,0].bar(np.arange(2)+offset,[val(r,k) for k in ['native_baseline_risk','native_selected_risk']],width=.3,label=label)
            axes[1,1].bar(np.arange(2)+offset,[val(r,k) for k in ['actual_risk_gap','actual_unsafe_exposure']],width=.3,label=label)
        axes[0,0].set_xticks(x,['Intervention','Baseline retained','WM updated']);axes[0,0].set_ylabel('Episode-mean rate (%)');axes[0,0].legend(fontsize=7)
        axes[0,1].set_xticks(range(len(ours)),[r['population'].replace('_','\n') for r in ours]);axes[0,1].set_ylabel('Mean |steering correction|')
        axes[1,0].set_xticks([0,1],['Before correction','After correction']);axes[1,0].set_ylabel('Native line-contact risk proxy')
        axes[1,1].set_xticks([0,1],['Measured risk gap','Unsafe exposure']);axes[1,1].set_ylabel('Actual geometry; descriptive')
        fig.tight_layout();done(fig,out/'exp2/figures/figure5_intervention',ours)
    kinds=['gain','noise','delay'];names=['Steering gain loss','Steering noise','Actuation delay']
    robustness=read_csv(out/'exp5/robustness_metrics.csv')
    def curve(ax,metric,kind,*,degradation=False):
        for method in methods:
            rows=sorted([r for r in summaries if r['method']==method and r['condition'] in ['nominal',kind]],key=lambda r:r['severity'])
            if not rows:continue
            x=np.asarray([r['severity']*100 if kind=='delay' else r['severity'] for r in rows])
            if degradation:
                entries=[next((s for s in robustness if s['method']==method and s['condition']==kind and val(s,'severity')==r['severity']),None) for r in rows]
                y=np.asarray([0. if r['condition']=='nominal' else val(s or {},'degradation_pp') for r,s in zip(rows,entries)])
                low=np.asarray([0. if r['condition']=='nominal' else val(s or {},'degradation_pp_ci95_low') for r,s in zip(rows,entries)])
                high=np.asarray([0. if r['condition']=='nominal' else val(s or {},'degradation_pp_ci95_high') for r,s in zip(rows,entries)])
            else:
                factor=100 if metric in ('success','crash','out_of_road') else 1
                y=np.asarray([factor*val(r,metric) for r in rows]);low=np.asarray([factor*val(r,metric+'_ci95_low') for r in rows]);high=np.asarray([factor*val(r,metric+'_ci95_high') for r in rows])
            ax.plot(x,y,'o-',color=COLORS[method],label=LABELS[method]);ax.fill_between(x,low,high,color=COLORS[method],alpha=.15)
        ax.set_xlabel('Delay (ms)' if kind=='delay' else 'Gain loss' if kind=='gain' else 'Noise std (normalized steer)')
    for number,degradation,ylabel in [(6,False,'Strict success (%)'),(7,True,'Degradation from own nominal (pp)')]:
        fig,axes=plt.subplots(1,3,figsize=(11,3.5))
        for ax,kind,title in zip(axes,kinds,names):curve(ax,'success',kind,degradation=degradation);ax.set_title(title);ax.set_ylabel(ylabel)
        axes[0].legend(fontsize=8);fig.tight_layout();done(fig,out/'exp5/figures'/f'figure{number}_robustness',dict(summaries=summaries,robustness=robustness))
    for number,metrics in [(8,['crash','out_of_road','min_body_clearance_m','risk_gap']),
                           (9,['lateral_rmse_m','heading_rmse_deg','steering_rate_rms','lateral_jerk_rms'])]:
        fig,axes=plt.subplots(4,3,figsize=(11,10))
        for j,kind in enumerate(kinds):
            for i,key in enumerate(metrics):curve(axes[i,j],key,kind);axes[i,j].set_ylabel(key.replace('_',' '))
        axes[0,0].legend(fontsize=7);fig.tight_layout();done(fig,out/'exp5/figures'/f'figure{number}_metrics',dict(metrics=metrics,summaries=summaries))
    for i,scene in enumerate(chosen):
        kind=kinds[i%3];severity=manifest['protocol']['perturbations'][kind][2]
        cases=[[lookup.get((m,scene,k,s,manifest['noise_seeds'][0] if k=='noise' else 1)) for m in methods] for k,s in [('nominal',0.),(kind,severity)]]
        if any(r is None for pair in cases for r in pair):continue
        fig,axes=plt.subplots(1,2,figsize=(11,4.5));data={}
        for ax,rows,title in zip(axes,cases,['Nominal',f'Moderate {kind}']):
            geo=load_geometry(rows[0]);road(ax,geo);data[title]={};local_traces=[]
            for r in rows:
                points=xy(r);m=r['method'];ax.plot(points[:,0],points[:,1],color=COLORS[m],label=LABELS[m]);data[title][m]=points.tolist()
                local_traces.append((points,COLORS[m],LABELS[m]))
            center=local_traces[0][0][len(local_traces[0][0])//2]
            inset(ax,geo,local_traces,center,[.6,.55,.35,.35])
            ax.set_title(f'{title}; scene {scene}');ax.legend(fontsize=7);ax.autoscale_view()
        fig.tight_layout();done(fig,out/'exp5/figures'/f'figure10_scene_{scene}_{kind}',data)
    fig,axes=plt.subplots(2,2,figsize=(9,7));keys=['risk_trigger_rate','intervention_rate','steering_correction','wm_active_update_rate']
    for ax,key in zip(axes.flat,keys):
        for kind,name in zip(kinds,names):
            data=sorted([r for r in summaries if r['method']==methods[1] and r['condition'] in ('nominal',kind)],key=lambda r:r['severity'])
            maximum=max(manifest['protocol']['perturbations'][kind]);ax.plot([r['severity']/maximum for r in data],[val(r,key) for r in data],'o-',label=name)
        ax.set_xlabel('Normalized severity (types reported separately)');ax.set_ylabel(key.replace('_',' '))
    axes[0,0].legend(fontsize=7);fig.tight_layout();done(fig,out/'exp5/figures/figure11_intervention_severity',dict(keys=keys,summaries=summaries))
    # Actual data only; missing fixed origins/conditions remain explicit.
    coverage=json.loads((out/'exp2/fixed_reference_coverage.json').read_text()) if (out/'exp2/fixed_reference_coverage.json').exists() else None
    if methods[1]==RETAINED_HYBRID:
        joint=manifest['protocol']['methods'][RETAINED_HYBRID]['joint_objective']
        method_label=(f"Retained hybrid MPPI, reward weight={joint['reward_weight']:g}, "
                      f"terminal Q weight={joint['q_weight']:g}.")
    else:
        method_label='WMEliteMPPI weight=0.5, terminal Q=true, original physical final selection.'
    reuse=manifest.get('reused_baseline')
    baseline_note=f" A episodes and fixed-reference traces reused from `{reuse['directory']}`." if reuse else ''
    report=f'''# Frozen MPR-MPC paper experiments\n\n{'TECHNICAL SMOKE: episodes cut at 60 steps; success rates are not full-task results.' if manifest['smoke'] else 'Fixed-scene regression/pilot; not a new independent generalization test.'}\n\nCompleted full/technical episode records: {len(episodes)}; unique maps: {len(set(r['scenario'] for r in episodes))}.\n\nModel SHA256: `{manifest['checkpoint_sha256']}`. Baseline: Lattice+SAC; Ours: {method_label}{baseline_note} No training or parameter search.\n\n## Results\n\n| Method | Condition | Severity | Episodes | Strict success | Collision | OOR | Lateral RMSE m | Heading RMSE deg | Planning P95 ms |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n'''
    def fmt(v):return 'NA' if v is None or not np.isfinite(v) else f'{v:.4f}'
    for r in summaries:report+='| '+ ' | '.join([r['method'],r['condition'],str(r['severity']),str(r['episodes'])]+[fmt(r.get(k)) for k in ['success','crash','out_of_road','lateral_rmse_m','heading_rmse_deg','total_planning_p95_ms']])+' |\n'
    report+='\n## Fixed reference and causal scope\n\n'+json.dumps(coverage,indent=2)+'\n\nFixed-reference branches replay actual controls AND planner calls, verify state/RNG/history and identical reference. The original Tracker is fed actual current state on the frozen path. Only the first proposal carrier control is replaced by this exact Tracker command; existing feedback-rollout offsets, sampling and selection remain unchanged. No SAC calls occur inside the local comparison window. Primary 0.5s and secondary 1.0s metrics report common valid horizons and early termination.\n'
    report+='\n## Interpretation and limitations\n\nFull-loop outcomes, local tracking quality, predicted-cost improvements and perturbation robustness are distinct claims. Technical/pilot results alone do not demonstrate improved success or robustness. Inspect paired differences, exact McNemar tests with Holm correction, map-cluster confidence intervals and own-nominal degradation. Noise repeats are clustered within maps; exact binary tests are reported separately per repeat. Secondary metric intervals are exploratory.\n\nRoad clearance uses the unbuffered real route corridor; environment termination retains the original 0.1m tolerance. Actor geometry uses actual vehicle footprints/OBBs and native cone radii. Road exterior penetration uses <=0.1m perimeter sampling, not an exact continuous penetration solver. Native MPPI line/sidewalk clearance is not all-object clearance. Missing actor clearance/unsupported fields remain null. Geometric unsafe exposure is a measured planar criterion, not a safety certificate or proof that tracking caused a failure. Unclassified failures remain Unclassified.\n\nAcceleration/jerk are aligned differences of measured velocities; no smoothing changes actual trajectories. Planning timing excludes logging/independent measurement work and must not be confused with real-time execution guarantees.\n'
    def table(title,records,columns):
        def display(value):
            if value is None or value=='':return 'NA'
            try:return fmt(float(value))
            except (ValueError,TypeError):return str(value)
        text='\n## '+title+'\n\n'
        if not records:return text+'Not available for this executed scope; no values fabricated.\n'
        text+='| '+' | '.join(columns)+' |\n| '+' | '.join(['---']*len(columns))+' |\n'
        return text+''.join('| '+' | '.join(display(r.get(k)) for k in columns)+' |\n' for r in records)
    fixed_path=out/'exp2/fixed_reference_statistics.json'
    fixed=json.loads(fixed_path.read_text()) if fixed_path.exists() else []
    report+=table('Fixed-reference paired differences (Ours minus Baseline)',fixed,
        ['window_steps','paired_origins','unique_maps','common_lateral_error_rms','common_heading_error_rms',
         'common_body_clearance_minimum','common_mean_planning_execution_risk_gap','common_lateral_jerk_rms'])
    report+='\nUnits: metres, degrees, dimensionless risk and m/s³ respectively. Paired confidence intervals are in fixed_reference_statistics.json; with a single map bootstrap differences degenerate and provide no population-level evidence. Missing origin slots and the >=100 origins / >=30 maps formal coverage target remain in coverage records.\n'
    report+=table('Intervention mechanism: all versus active steps (fractions)',ours,
        ['population','steps','unique_maps','intervention','baseline_selected','wm_elite_applied',
         'abs_steering_correction','wm_elite_weight_l1','wm_elite_mean_update_l2','actual_risk_gap'])
    report+='\nThe before/after native risk proxy is a line-contact diagnostic, not all-actor collision risk. Predicted optimization and actual execution changes are reported separately; active-step populations are selected descriptively by the existing trigger, not independent random treatment groups.\n'
    report+=table('Own-nominal robustness (degradation in percentage points)',robustness,
        ['method','condition','severity','nominal_success','success','degradation_pp','retention','retention_ci95_low','retention_ci95_high'])
    gainpath=out/'exp5/robustness_gain.json'
    gains=json.loads(gainpath.read_text()) if gainpath.exists() else []
    report+=table('Paired robustness gain',gains,['condition','severity','robustness_gain_pp','robustness_gain_pp_ci95_low','robustness_gain_pp_ci95_high'])
    report+=table('Normalized retention AUC by perturbation type',read_csv(out/'exp5/robustness_auc.csv'),
        ['method','condition','complete_levels','normalized_retention_auc','normalized_retention_auc_ci95_low','normalized_retention_auc_ci95_high'])
    pairpath=out/'exp5/paired_statistics.json'
    paired=json.loads(pairpath.read_text()) if pairpath.exists() else []
    report+=table('Paired task outcomes; exact McNemar with Holm correction',paired,
        ['condition','severity','unique_scenarios','success','success_ci95_low','success_ci95_high','rescued','induced','mcnemar_p_exact','mcnemar_p_holm'])
    report+=table('Latency (milliseconds); all control steps including first calls',summaries,
        ['method','condition','severity','total_planning_p50_ms','total_planning_p95_ms','total_planning_p99_ms',
         'mppi_planning_p50_ms','mppi_planning_p95_ms','mppi_planning_p99_ms','over100ms_fraction'])
    report+='\nLocal MPPI time is preserved before Coordinator overwrites its same-name full-planning field. Two parallel workers share CPU/GPU resources; real-time claims require a separate uncontended single-worker measurement. No value above 100ms is treated as satisfying the 100ms control reference.\n'
    transitions=read_csv(out/'exp5/failure_transition.csv')
    report+='\n## Failure transitions and evidence limits\n\n'+json.dumps({label:sum(r['transition']==label for r in transitions) for label in ['stable_success','rescued_failure','induced_failure','persistent_failure']},indent=2)+'\n\nSee failure_transition.csv for native road/object/vehicle events and measured reference-safe/execution-unsafe flags. These observed geometry flags do not establish tracking causation; unresolved causal classes remain Unclassified.\n'
    report+='\n## Implementation and reproducibility\n\nOnly the independent Experiments directory was added: frozen-model construction, post-planning actuation wrapper, exact fixed-reference runner, measured geometry/telemetry, scenario-cluster statistics and offline plotting. Original planner/model/profile files are unchanged. See Experiments/README.md for the full launch, strict resume and plot-only commands. Raw records, effective configs, initial-state hashes and manifest are authoritative. This fixed cohort has been repeatedly used for development and is not an independent generalization set.\n'
    report+='\n## Outputs\n\n- `exp2/summary.csv`, `exp2/paired_comparisons.csv`, `exp2/fixed_reference_metrics.csv`\n- `exp5/summary.csv`, `exp5/paired_statistics.json`, `exp5/robustness_metrics.csv`, `exp5/robustness_gain.json`, `exp5/robustness_auc.csv`\n- Failure transitions and scene lists in each experiment directory; raw per-control telemetry/actual poses remain under `telemetry/` and `trajectories/`.\n- Figure paths (each PDF/SVG/600dpi PNG):\n'+''.join('- `'+p+'`\n' for p in figures)
    (out/'FINAL_REPORT.md').write_text(report)
    analysis_files=list((ROOT/'Experiments/plotting').glob('*.py'))+[ROOT/'Experiments/common/statistics.py']
    save_json(out/'figure_manifest.json',dict(figures=figures,formats=['pdf','svg','png'],png_dpi=600,
        analysis_code_sha256={str(p.relative_to(ROOT)):sha(p) for p in analysis_files},
        technical_or_pilot=technical,fixed_reference_figures=len(pairs[:8]),all_positions_are_measured=True))
