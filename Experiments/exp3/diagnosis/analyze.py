import itertools,json,math
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr,kendalltau
from evaluation_statistics import cluster_intervals
from Experiments.common.io import save_json,atomic_csv


def ranking(score,truth,*,epsilon=1e-4,score_epsilon=1e-6):
    p,y=np.asarray(score,float),np.asarray(truth,float)
    if len(y)<2 or not np.isfinite(p).all() or not np.isfinite(y).all():return dict(available=False)
    pair=list(itertools.combinations(range(len(y)),2));valid=[(i,j) for i,j in pair if abs(y[i]-y[j])>epsilon]
    def correct(i,j):return .5 if abs(p[i]-p[j])<=score_epsilon else float((p[i]-p[j])*(y[i]-y[j])>0)
    accuracy=float(np.mean([correct(i,j) for i,j in valid])) if valid else None
    best=np.flatnonzero(p>=p.max()-score_epsilon);actual_best=y.max()
    actual_top=set(np.argsort(-y,kind='stable')[:min(3,len(y))]);pred_top=set(np.argsort(-p,kind='stable')[:min(3,len(y))])
    return dict(available=True,candidates=len(y),all_pairs=len(pair),valid_pairs=len(valid),near_tie_pairs=len(pair)-len(valid),
        pair_accuracy=accuracy,all_pair_accuracy=float(np.mean([correct(i,j) if abs(y[i]-y[j])>epsilon else .5 for i,j in pair])),
        spearman=float(spearmanr(p,y).statistic) if np.ptp(p)>0 and np.ptp(y)>0 else None,
        kendall=float(kendalltau(p,y).statistic) if np.ptp(p)>0 and np.ptp(y)>0 else None,
        top1_accuracy=float(np.mean(y[best]>=actual_best-epsilon)),top1_regret=float(actual_best-np.mean(y[best])),
        top3_recall=len(actual_top&pred_top)/len(actual_top),selected_actual_return=float(np.mean(y[best])),
        tie_policy='Actual near-ties excluded from primary pairs; predicted ties score .5; top1 tied scores averaged, never oracle-selected')


def original_hybrid(physical,value,beta=.5):
    physical=np.asarray(physical);value=np.asarray(value);logits=beta*(physical-physical.max())
    floor=max(.01,.001*np.mean(np.abs(value)))
    if np.isfinite(value).all() and np.std(value)>floor:logits=logits+.5*(value-value.mean())/np.std(value)
    return logits


def datasets(out,split):
    for p in sorted((out/'labels'/split).glob('*/*/labels.json')):
        labels=json.loads(p.read_text())
        if not labels.get('available'):continue
        scene,step=labels['scene'],labels['step'];origin=out/'sources'/split/str(scene)/'origins'/f'{step:04d}'
        with np.load(origin/'candidates.npz') as npz:data={k:npz[k] for k in npz.files}
        yield labels,data,origin


def analyze(out,manifest,split='development'):
    config=manifest['protocol'];rows=[];scales=[];terminal=[];groups=[]
    for labels,data,origin in datasets(out,split):
        scene,step=labels['scene'],labels['step'];physical=data['i0_physical_scores'];r=data['i0_wm_prefix_reward'];q=data['i0_wm_discounted_terminal_q']
        predictions={'physical':physical,'reward_only':r,'terminal_q_only':q,'reward_q':r+q,
            'original_hybrid':original_hybrid(physical,r+q,float(data.get('physical_beta',.5)))}
        for k in [.25,.5]:predictions[f'kappa_{k}']=r+k*q
        members=data['i0_wm_q_members'];sd=data['i0_wm_q_std']*data['i0_wm_terminal_discount']
        for eta in [.5,1.]:predictions[f'conservative_{eta}']=r+q-eta*sd
        lock=out/'phase2_selection/selected_hybrid.json'
        if lock.exists():
            options=json.loads(lock.read_text())['options']
            if options.get('id','P0')=='P0':predictions['selected_hybrid']=physical
            else:
                import torch
                from Experiments.exp3.scoring.fusion import calibrated_weights
                v=r+float(options['kappa'])*(q-float(options.get('eta',0.))*sd)
                predictions['selected_wm']=v
                weights,_=calibrated_weights(torch.tensor(physical,dtype=torch.float32),torch.tensor(v,dtype=torch.float32),
                    torch.tensor(data['i0_physical_weights'],dtype=torch.float32),beta=float(data.get('physical_beta',.5)),options=options)
                predictions['selected_hybrid']=np.log(np.maximum(weights.numpy(),1e-30))
        for label,windows in [('sequence_feedback',[5,10]),('first_action_common_physical',[5,10,20])]:
            for window in windows:
                lookup={entry['candidate']:next((w for w in entry['measured_windows'] if w['window']==window),None)
                    for entry in labels['results'] if entry['label']==label}
                # Candidate0 is SAC baseline. Primary ranking covers SAME Top8;
                # do not silently include a different pool for one score.
                if any(lookup.get(i) is None for i in range(1,9)):continue
                truth=np.array([lookup[i]['discounted_return'] for i in range(1,9)])
                safe=np.array([not (lookup[i]['crash'] or lookup[i]['out_of_road']) for i in range(1,9)])
                for name,pred in predictions.items():
                    for subset,mask in [('all',np.ones(8,bool)),('native_no_event',safe)]:
                        metric=ranking(pred[mask],truth[mask],epsilon=config['return_tie_epsilon'],score_epsilon=config['score_tie_epsilon'])
                        rows.append(dict(scenario=scene,origin_step=step,label=label,window=window,score=name,subset=subset,**metric))
                if label=='first_action_common_physical' and window==20:
                    groups.append(dict(scenario=scene,origin_step=step,physical=physical,reward=r,q=q,sd=sd,truth=truth,safe=safe,
                        actual_cost=np.array([lookup[i]['cost'] for i in range(1,9)])))
                    for i in range(5):
                        metric=ranking(r+data['i0_wm_terminal_discount']*members[:,i],truth,epsilon=config['return_tie_epsilon'])
                        terminal.append(dict(scenario=scene,origin_step=step,q_member=i,**metric))
        # All four iterations: numerical influence, not fabricated real labels.
        for iteration in range(4):
            prefix=f'i{iteration}_';reward=data[prefix+'wm_prefix_reward'];tail=data[prefix+'wm_discounted_terminal_q'];value=reward+tail
            phy=data[prefix+'physical_scores'];pw=data[prefix+'physical_weights'];logits=original_hybrid(phy,value,float(data.get('physical_beta',.5)))
            weights=np.exp(logits-logits.max());weights/=weights.sum()
            entropy=lambda x:float(-np.sum(x*np.log(np.maximum(x,1e-30))))
            scales.append(dict(scenario=scene,origin_step=step,iteration=iteration,
                reward_std=float(np.std(reward)),reward_range=float(np.ptp(reward)),discounted_q_std=float(np.std(tail)),value_std=float(np.std(value)),value_range=float(np.ptp(value)),
                q_ensemble_std=float(np.mean(data[prefix+'wm_q_std'])),noise_floor=max(.01,.001*float(np.mean(abs(value)))),
                noise_guard_passed=bool(np.std(value)>max(.01,.001*np.mean(abs(value)))),
                physical_logits_std=float(np.std(np.log(np.maximum(pw,1e-30)))),wm_logits_std=.5 if np.std(value)>max(.01,.001*np.mean(abs(value))) else 0.,
                physical_entropy=entropy(pw),hybrid_entropy=entropy(weights),physical_ess=float(1/np.sum(pw**2)),hybrid_ess=float(1/np.sum(weights**2)),weight_l1=float(np.sum(abs(weights-pw))),
                parameter_sequence_pair_distance=float(np.mean([np.linalg.norm(a-b) for a,b in itertools.combinations(data[prefix+'parameters'],2)])),
                first_action_unique=len(np.unique(data[prefix+'applied_actions'][:,0],axis=0)),
                original_hybrid_changed_action=bool(not np.array_equal(data['physical_selected_action'],data['original_hybrid_selected_action'])),
                source_real_labels='iteration0 only; later iterations have prediction diagnostics, not fabricated actual returns'))
    target=out/('phase1_diagnosis' if split=='development' else f'{split}_ranking')
    atomic_csv(target/'ranking_diagnostics.csv',rows);atomic_csv(target/'score_scale_diagnostics.csv',scales);atomic_csv(target/'terminal_q_analysis.csv',terminal)
    summaries=[]
    grouped=defaultdict(list)
    for row in rows:
        if row.get('available'):grouped[row['score'],row['label'],row['window'],row['subset']].append(row)
    metrics=['pair_accuracy','spearman','kendall','top1_accuracy','top1_regret','top3_recall','selected_actual_return']
    for key,items in grouped.items():
        # Equal map means; multiple origins/pairs from one map stay dependent.
        permap=[]
        for scene in sorted({r['scenario'] for r in items}):
            row=dict(scenario=scene)
            for name in metrics:
                values=[r[name] for r in items if r['scenario']==scene and r.get(name) is not None and np.isfinite(r[name])]
                row[name]=float(np.mean(values)) if values else None
            permap.append(row)
        summaries.append(dict(score=key[0],label=key[1],window=key[2],subset=key[3],origins=len(items),unique_maps=len(permap),
            all_pairs=sum(r['all_pairs'] for r in items),valid_pairs=sum(r['valid_pairs'] for r in items),
            **cluster_intervals(permap,{k:(k,None) for k in metrics},samples=config['bootstrap_samples'],seed=config['bootstrap_seed'])))
    save_json(target/'ranking_statistics.json',summaries);atomic_csv(target/'ranking_statistics.csv',summaries)
    return summaries,groups,rows


def select_development(out,manifest):
    summaries,groups,rows=analyze(out,manifest,'development');c=manifest['protocol']['calibration']
    if len(groups)<manifest['protocol']['development_label_states']:
        raise RuntimeError('Cannot select/declare WM unreliable before all preregistered real development labels exist')
    eligible=[];rejected=[]
    p=next((r for r in summaries if r['score']=='physical' and r['label']=='first_action_common_physical' and r['window']==20 and r['subset']=='all'),None)
    correlations=[]
    for g in groups:
        uncertainties=[];errors=[]
        v=g['reward']+g['q']
        for i,j in itertools.combinations(range(8),2):
            if abs(g['truth'][i]-g['truth'][j])<=manifest['protocol']['return_tie_epsilon']:continue
            uncertainties.append(float(np.hypot(g['sd'][i],g['sd'][j])))
            errors.append(float((v[i]-v[j])*(g['truth'][i]-g['truth'][j])<0))
        if len(errors)>=3 and np.ptp(uncertainties)>0 and np.ptp(errors)>0:
            correlations.append(dict(scenario=g['scenario'],rho=float(spearmanr(uncertainties,errors).statistic)))
    uncertainty=cluster_intervals(correlations,{'rho':('rho',None)},samples=5000,seed=manifest['protocol']['bootstrap_seed']) if correlations else {}
    conservative_allowed=uncertainty.get('rho',0)>=c['minimum_ensemble_error_correlation'] and uncertainty.get('rho_ci95_low',-1)>0
    for row in summaries:
        if row['label']!='first_action_common_physical' or row['window']!=20 or row['subset']!='all' or row['score'] in ['physical','terminal_q_only','original_hybrid']:continue
        ok=(row['unique_maps']>=c['minimum_valid_scene_count'] and row['pair_accuracy'] is not None and
            row['pair_accuracy']>=c['minimum_pair_accuracy'] and row['pair_accuracy_ci95_low']>c['minimum_pair_accuracy_ci_low'] and
            p is not None and row['top1_regret']<p['top1_regret'])
        # Ensemble variance is not calibrated uncertainty: require actual
        # correlation with pair ordering error before considering conservative Q.
        if row['score'].startswith('conservative') and not conservative_allowed:ok=False
        (eligible if ok else rejected).append(row)
    eligible.sort(key=lambda r:(r['top1_regret'],-r['pair_accuracy']))
    choice=eligible[0] if eligible else None
    if not choice:
        options=dict(manifest['protocol']['methods']['P0'],id='P0',reliable=False,
            decision='No development value passes preregistered reliability AND regret gate; preserve Physical MPPI')
        candidates={}
    else:
        name=choice['score'];eta=float(name.split('_')[-1]) if name.startswith('conservative') else 0.
        kappa=0. if name=='reward_only' else 1. if name=='reward_q' or name.startswith('conservative') else float(name.split('_')[-1])
        all_delta=[];all_error=[];phy=[]
        for g in groups:
            v=g['reward']+kappa*(g['q']-eta*g['sd']);y=g['truth']
            for i,j in itertools.combinations(range(8),2):
                all_delta.append(abs(v[i]-v[j]));all_error.append(abs((v[i]-v[j])-(y[i]-y[j])));phy.append(abs(g['physical'][i]-g['physical'][j]))
        scale=max(.01,float(np.median(all_delta)));noise=max(.01,float(np.quantile(all_error,.5)))
        common=dict(weight=.5,kappa=kappa,eta=eta,value_scale=scale,noise_floor=noise,physical_scale=max(1e-6,float(np.median(phy))),
            min_value_std=.01,relative_std_floor=.001,clip=2.,reliable=True,final_value=False)
        candidates={'H1':dict(common,id='H1',fusion='calibrated'),'H2':dict(common,id='H2',fusion='adaptive')}
        options=None
    save_json(out/'phase2_selection/development_gate.json',dict(eligible=eligible,rejected=rejected,selected_value=choice,
        candidates=candidates,locked_physical_if_none=options,conservative_Q_status=dict(allowed=conservative_allowed,development_correlation=uncertainty),
        H3_H4_status='Not advanced: no verified physical execution-error-derived admission tolerance; no arbitrary risk relaxation'))
    return options,candidates
