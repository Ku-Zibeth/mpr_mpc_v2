#!/usr/bin/env bash
# Offline figures/verification only; no simulation and no controller changes.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
/home/kzb/anaconda3/envs/tdmpc2/bin/python -u - "$1" <<'PY'
from pathlib import Path
import ast,csv,json,sys
import numpy as np
import evaluate_model_suite
from Experiments.common.io import read_steps,save_json,sha,ROOT
from Experiments.plotting.paper_style import style
from Experiments.plotting.road_renderer import road,actor_patch
import matplotlib.pyplot as plt
from PIL import Image
import xml.etree.ElementTree as ET

out=Path(sys.argv[1]).resolve();protocol=json.loads((out/'protocol.json').read_text());folder=out/'figures';folder.mkdir(exist_ok=True);figures=[]
style()
def save(fig,name,data):
    for ext in ['pdf','svg','png']:fig.savefig(folder/(name+'.'+ext),dpi=600,bbox_inches='tight')
    plt.close(fig);save_json(out/'figure_data'/f'{name}.json',data);figures.append(name)
def readcsv(file):return list(csv.DictReader(file.open()))
pairs=readcsv(out/'layer1/confirmation_pairs.csv')
selected=[r for r in pairs if r['near']=='True' and r['score']=='reward' and r['label']=='sequence_feedback' and r['window']=='5']
fig,axes=plt.subplots(1,2,figsize=(11,4))
if selected:
    x=np.array([float(r['physical_difference']) for r in selected]);v=np.array([float(r['wm_difference']) for r in selected]);y=np.array([float(r['actual_return_difference']) for r in selected])
    plot=axes[0].scatter(x,v,c=y,cmap='coolwarm',s=16,alpha=.65);fig.colorbar(plot,ax=axes[0],label='Actual matched5-step return difference')
    axes[0].set_xlabel('Within-origin physical score difference');axes[0].set_ylabel('WM decoded reward-return difference')
    axes[1].scatter(v,y,s=16,alpha=.65,color='#2878B5');axes[1].set_xlabel('WM reward-return difference');axes[1].set_ylabel('Actual matched5-step return difference')
    for ax in axes:ax.axhline(0,color='.6',lw=.7);ax.axvline(0,color='.6',lw=.7)
fig.suptitle('New30 confirmation: prespecified physical-near pairs (dependent within scenes)');fig.tight_layout()
save(fig,'layer1_near_pair_complementarity',selected)
effects=readcsv(out/'layer2/confirmation_paired_differences.csv');fig,axes=plt.subplots(1,3,figsize=(13,4))
for ax,key in zip(axes,['body_clearance','mean_geometry_risk','lateral_jerk_rms']):
    for i,(method,baseline) in enumerate([('P0','Tracker'),('P1','P0'),('P2','P0')]):
        rows=[r for r in effects if r['method']==method and r['baseline']==baseline and r['window']=='10' and r.get(key)]
        y=[float(r[key]) for r in rows];ax.scatter(np.full(len(y),i),y,alpha=.5,s=18,color=['#2878B5','#E69F00','#D62728'][i])
        if y:ax.plot([i-.15,i+.15],[np.mean(y)]*2,color='black',lw=2)
    ax.axhline(0,color='.5',lw=.7);ax.set_xticks([0,1,2],['Physical\n−Tracker','WM+Q\n−Physical','Reward WM\n−Physical']);ax.set_ylabel(key+' actual difference')
fig.suptitle('All new-map paired effects; no favorable-case filtering');fig.tight_layout();save(fig,'layer2_all_scene_quality_effects',effects)
colors={'Tracker':'#777777','P0':'#2878B5','P1':'#E69F00','P2':'#D62728'}
# Case display is the first three REGISTERED maps, never best improvement.
for scene in protocol['confirmation_scenes'][:3]:
    files=sorted((out/'paired/confirmation'/str(scene)).glob('*/results.json'))
    if not files:continue
    file=files[0];pair=json.loads(file.read_text());step=pair['origin_step'];origin=out/'sources/confirmation'/str(scene)/'origins'/f'{step:04d}'
    meta=json.loads((origin/'origin.json').read_text());reference=np.asarray(meta['reference']['xy']);fig,axes=plt.subplots(2,2,figsize=(11,8));road(axes[0,0],json.loads((file.parent/'road.json').read_text()))
    axes[0,0].plot(reference[:,0],reference[:,1],'--',color='.5',label='Same frozen SAC reference');traces={}
    for actor in meta.get('initial_actors',[]):actor_patch(axes[0,0],actor,alpha=.2)
    for branch in pair['branches']:
        rows=read_steps(out/branch['raw_path']);name=branch['method'];xy=np.array([[rows[0]['pre']['x'],rows[0]['pre']['y']]]+[[r['ego_x'],r['ego_y']] for r in rows]);t=np.arange(1,len(rows)+1)*.1
        axes[0,0].plot(xy[:,0],xy[:,1],color=colors[name],label=name,lw=1.4)
        axes[0,1].plot(t,[r['applied_steering'] for r in rows],color=colors[name],label=name)
        axes[1,0].plot(t,[r['actual_road_boundary_clearance'] for r in rows],color=colors[name],label=name)
        axes[1,1].plot(t,np.cumsum([.995**i*r['environment_reward'] for i,r in enumerate(rows)]),color=colors[name],label=name)
        traces[name]=rows
    center=reference[0];axes[0,0].set_xlim(center[0]-12,center[0]+35);axes[0,0].set_ylim(center[1]-15,center[1]+20);axes[0,0].legend(fontsize=7)
    axes[0,1].set_ylabel('Applied normalized steering');axes[1,0].set_ylabel('Actual signed road clearance (m)');axes[1,1].set_ylabel('Actual discounted return')
    for ax in [axes[0,1],axes[1,0],axes[1,1]]:ax.set_xlabel('Real execution time (s)')
    fig.suptitle(f'Fixed preregistered case: scene {scene}, origin {step}; actual trajectories');fig.tight_layout();save(fig,f'layer2_registered_case_{scene}',dict(origin=meta,traces=traces))
checks=[];mapping_errors=0;reward_errors=0;reward_checked_steps=0;return_errors=0;actual_branches=set()
for file in (out/'labels/confirmation').glob('*/*/labels.json'):
    labels=json.loads(file.read_text())
    for b in labels['results']:
        raw=out/b['raw_path'];rows=read_steps(raw);actual_branches.add(str(raw));mapping_errors+=sum(not r['action_mapping_verified'] for r in rows)
        for r in rows:
            if r.get('actual_tdmpc2_reward') is not None:
                reward_checked_steps+=1;reward_errors+=abs(r['environment_reward']-r['actual_tdmpc2_reward'])>1e-6
        for metric in b['measured_windows']:
            expected=sum(.995**i*r['environment_reward'] for i,r in enumerate(rows[:metric['window']]))
            return_errors+=abs(expected-metric['discounted_return'])>1e-9
for file in (out/'paired/confirmation').glob('*/*/results.json'):
    p=json.loads(file.read_text());scene=p['scenario'];step=p['origin_step'];first=[];reference_verified=True
    origin=out/'sources/confirmation'/str(scene)/'origins'/f'{step:04d}'/'origin.json'
    reference=json.loads(origin.read_text())['reference']
    for b in p['branches']:
        rows=read_steps(out/b['raw_path']);first.append(rows[0]['pre']);mapping_errors+=sum(not r['action_mapping_verified'] for r in rows)
        reference_verified=reference_verified and all(r['reference_trajectory']==reference for r in rows)
        for m in b['metrics']:
            expected=sum(.995**i*r['environment_reward'] for i,r in enumerate(rows[:m['window']]))
            return_errors+=abs(expected-m['discounted_return'])>1e-9
    checks.append(dict(scene=scene,origin_step=step,all_same_pre_vehicle_state=all(r==first[0] for r in first),same_reference=reference_verified,methods=len(first)))
save_json(out/'same_reference_checks.json',checks)
for name in json.loads((out/'figure_manifest.json').read_text())['figures']+figures:
    ET.parse(folder/(name+'.svg'))
    with Image.open(folder/(name+'.png')) as im:
        if abs(im.info['dpi'][0]-600)>1:raise RuntimeError('PNG DPI mismatch')
save_json(out/'supplement_verification.json',dict(actual_unique_candidate_branches=len(actual_branches),same_reference_origins=len(checks),
    all_same_initial_vehicle=all(c['all_same_pre_vehicle_state'] for c in checks),all_frozen_reference=all(c['same_reference'] for c in checks),
    executed_action_mapping_errors=mapping_errors,real_reward_definition_errors=reward_errors,real_return_recalculation_errors=return_errors,
    reward_definition_checked_steps=reward_checked_steps,fixed_reference_reward_crosscheck_scope='Uses inherited environment reward contract; explicit tdmpc2_reward duplicate field is available in candidate labels, not fixed-reference raw rows',
    checkpoint_unchanged=sha(ROOT/'models/wm200k_rl300k.pt')==protocol['checkpoint_sha256'],
    supplement_script_sha256=sha(ROOT/'Experiments/exp3/mechanism_followup/supplement.sh'),
    figures=figures,png_dpi=600,original_results_not_modified=True))
print('SUPPLEMENT VERIFICATION',len(checks),'paired origins; mapping errors',mapping_errors,'return errors',return_errors,flush=True)
PY
