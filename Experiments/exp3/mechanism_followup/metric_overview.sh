#!/usr/bin/env bash
# Display saved observed mean effects. No model inference or environment calls.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
/home/kzb/anaconda3/envs/tdmpc2/bin/python -u - "$@" <<'PY'
from pathlib import Path
import csv,json,sys
import numpy as np
import evaluate_model_suite
from Experiments.common.io import save_json,atomic_csv,sha,ROOT
from Experiments.plotting.paper_style import style
import matplotlib.pyplot as plt

out=Path(sys.argv[1]).resolve();rep=Path(sys.argv[2]).resolve();folder=out/'figures'
groups={name:json.loads((directory/'layer2/confirmation_statistics.json').read_text()) for name,directory in [('initial30',out),('fresh30',rep)]}
info=json.loads((out/'layer1/confirmation_statistics.json').read_text());style();figures=[]
def save(fig,name,data):
    fig.tight_layout()
    for ext in ['pdf','svg','png']:fig.savefig(folder/(name+'.'+ext),dpi=600,bbox_inches='tight')
    plt.close(fig);save_json(out/'figure_data'/f'{name}.json',data);figures.append(name)
def row(cohort,method,baseline,window,metric):return next(r for r in groups[cohort] if (r['method'],r['baseline'],r['window'],r['metric'])==(method,baseline,window,metric))
def point(ax,x,r,scale,color,label=None):
    if r['mean'] is None:return
    m=r['mean']*scale;lo=r['ci95_low']*scale;hi=r['ci95_high']*scale
    ax.errorbar(x,m,yerr=[[max(0,m-lo)],[max(0,hi-m)]],fmt='o',color=color,capsize=3,label=label)

# Information comparison under the fixed physical-near condition.
fig,axes=plt.subplots(1,2,figsize=(10,4));data=[]
for ax,label,window in [(axes[0],'sequence_feedback',5),(axes[1],'first_action_common_physical',20)]:
    for i,(score,metric,color,name) in enumerate([('reward','physical_pair_accuracy','#2878B5','Physical'),('reward','wm_pair_accuracy','#D62728','WM Reward'),('reward_q','wm_pair_accuracy','#E69F00','WM Reward+Q')]):
        r=next(x for x in info if x['label']==label and x['window']==window and x['score']==score and x['metric']==metric and x['quantile']=='0.25' and x['subset']=='all_near')
        ax.bar(i,100*r['mean'],color=color);point(ax,i,r,100,'black');data.append(dict(display=name,**r))
    ax.axhline(50,color='.5',ls='--',lw=.8);ax.set_xticks([0,1,2],['Physical','WM\nReward','WM\nReward+Q']);ax.set_ylabel('Pair agreement with actual return (%)')
    ax.set_title('Matched5-step sequence' if window==5 else 'H1-transfer diagnostic, 2s labels')
save(fig,'observed_wm_ranking_comparison',data)

# Combined MPPI versus direct tracking, with both cohorts shown.
means=list(csv.DictReader((out/'absolute_one_second_summary.csv').open()));fig,axes=plt.subplots(1,3,figsize=(13,4));data=[]
for i,(cohort,original,color) in enumerate([('initial30','confirmation30','#999999'),('fresh30','focused_replication30','#2878B5')]):
    for j,(method,display) in enumerate([('Tracker','Tracker'),('P1','Hybrid')]):
        r=next(x for x in means if x['cohort']==original and x['method']==method)
        axes[0].bar(i*3+j,100*float(r['lateral_error_rms']),color=color,alpha=.5 if method=='Tracker' else 1)
        data.append(r)
    for window,offset in [(5,-.04),(10,0),(20,.04)]:
        r=row(cohort,'P1','Tracker',window,'obstacle_clearance');point(axes[1],window*.1+offset,r,100,color,label=cohort if window==5 else None);data.append(dict(cohort=cohort,**r))
    r=row(cohort,'P1','Tracker',10,'unsafe_exposure');point(axes[2],i,r,100,color);data.append(dict(cohort=cohort,**r))
axes[0].set_xticks([0,1,3,4],['Initial\nTracker','Initial\nHybrid','Fresh\nTracker','Fresh\nHybrid']);axes[0].set_ylabel('1s lateral RMSE (cm)');axes[0].set_title('Lower is better')
axes[1].axhline(0,color='.5',lw=.8);axes[1].set_xticks([.5,1,2]);axes[1].set_xlabel('Execution window (s)');axes[1].set_ylabel('Obstacle clearance gain (cm)');axes[1].set_title('Hybrid minus Tracker');axes[1].legend(fontsize=8)
axes[2].axhline(0,color='.5',lw=.8);axes[2].set_xticks([0,1],['Initial30','Fresh30']);axes[2].set_ylabel('Unsafe-exposure change (pp)');axes[2].set_title('1s, lower is better')
save(fig,'observed_execution_improvements',data)

# Show incremental WM effects, including non-improving cohort means, to avoid
# presenting one favorable batch as a consistent improvement.
fig,axes=plt.subplots(2,3,figsize=(12,7));data=[]
specs=[('lateral_error_rms',100,'Lateral RMSE change (cm)'),('heading_error_rms',1,'Heading RMSE change (deg)'),
       ('mean_geometry_risk',1,'Geometry-risk change'),('unsafe_exposure',100,'Unsafe-exposure change (pp)'),
       ('actor_clearance',100,'Vehicle clearance gain (cm)'),('discounted_return',1,'2s discounted-return gain')]
for ax,(metric,scale,title) in zip(axes.flat,specs):
    window=20 if metric=='discounted_return' else 10
    for i,(cohort,color) in enumerate([('initial30','#999999'),('fresh30','#D62728')]):
        r=row(cohort,'P1','P0',window,metric);point(ax,i,r,scale,color);data.append(dict(cohort=cohort,**r))
    ax.axhline(0,color='.5',lw=.8);ax.set_xticks([0,1],['Initial30','Fresh30']);ax.set_ylabel(title);ax.set_title('Higher better' if metric in ['actor_clearance','discounted_return'] else 'Lower better')
save(fig,'observed_wm_incremental_effects',data)

fig,axes=plt.subplots(2,2,figsize=(10,7));data=[]
for ax,metric,scale,title in zip(axes.flat,
    ['body_clearance','discounted_return','cost','minimum_ttc'],[100,1,1,1],
    ['Body clearance gain (cm)','Actual discounted-return gain','Actual safety-cost change','Minimum TTC gain (s)']):
    labels=[]
    for i,(cohort,color) in enumerate([('initial30','#999999'),('fresh30','#2878B5')]):
        r=row(cohort,'P1','Tracker',10,metric);point(ax,i,r,scale,color);data.append(dict(cohort=cohort,**r));labels.append(f'{cohort}\nN={r["maps"]}')
    ax.axhline(0,color='.5',lw=.8);ax.set_xticks([0,1],labels);ax.set_ylabel(title);ax.set_title('Lower better' if metric=='cost' else 'Higher better')
save(fig,'observed_batch_specific_effects',data)

low={'lateral_error_rms','heading_error_rms','lateral_jerk_rms','longitudinal_jerk_rms','steering_rate_rms','lateral_acceleration_rms','mean_geometry_risk','unsafe_exposure','cost','crash','out_of_road','mean_risk_gap'}
high={'body_clearance','road_clearance','actor_clearance','obstacle_clearance','minimum_ttc','discounted_return','common_return_gain','native_progress'}
rows=[]
for cohort,values in groups.items():
    for r in values:
        m=r['mean'];metric=r['metric']
        if m is None or abs(m)<=1e-12:continue
        if not ((metric in low and m<0)or(metric in high and m>0)):continue
        rows.append(dict(cohort=cohort,**r,classification='Observed favorable mean, not necessarily significant or replicated',direction='lower' if metric in low else 'higher'))
atomic_csv(out/'observed_improved_metrics.csv',rows)
save_json(out/'metric_overview_figures.json',dict(figures=figures,formats=['pdf','svg','png'],png_dpi=600,
    no_new_simulation=True,data_unchanged=True,mean_direction_not_equated_to_proven_benefit=True,
    script_sha256=sha(ROOT/'Experiments/exp3/mechanism_followup/metric_overview.sh')))
print('METRIC OVERVIEW:',len(rows),'favorable mean rows;',len(figures),'figures')
PY
