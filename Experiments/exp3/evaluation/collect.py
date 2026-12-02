import json,time,copy
from pathlib import Path
from dataclasses import replace
import numpy as np
import torch
from evaluation_pairing import snapshot,digest
from evaluation_success import apply_collision_failure
from Experiments.common.io import save_json,atomic_csv,path_record,clean
from Experiments.common.telemetry import Recorder,summarize
from Experiments.exp3.evaluation.engine import Runner,atomic_torch,save_rows,rng_capture,rng_restore,window_metrics
from Experiments.exp3.scoring.local_mppi import CoordinatedMPPI,cpu,clone_for
from Experiments.exp3.scoring.value import DecomposedValue
from planning.tracking_evaluator import TrackingTrajectoryEvaluator


def audit_origin(runner,origin,directory,*,reward_only=False):
    p=runner.agent.planner;source_mp=runner.mp;plan=runner.agent.last_plan;source_rng=rng_capture()
    inputs=source_mp.last_inputs;z0=inputs['z_t'];baseline=inputs['baseline'];evaluator=inputs['tracking_evaluator'];ctx=inputs['tracking_context']
    # Candidate capture is a deterministic shadow AFTER the timed real plan.
    # It never advances the executing sampler or gets counted as online time.
    mp=clone_for(p,runner.options)
    mp.audit_enabled=True;mp.generator.set_state(inputs['generator_state'])
    replay=mp.plan(z0,baseline,eval_mode=True,tracking_evaluator=evaluator,tracking_context=ctx)
    if not torch.equal(replay.action.cpu(),plan.action.cpu()) or not torch.equal(mp.generator.get_state(),source_mp.generator.get_state()):
        raise RuntimeError('Diagnostic candidate shadow changed source decision/sampling state')
    frame={};base=DecomposedValue(p.evaluator,5,kappa=0. if reward_only else 1.,capture_q=not reward_only)
    for i,record in enumerate(mp.audit):
        prediction=base(z0,baseline.new_tensor(record['applied_actions']))
        for name,value in record.items():
            if name=='components':
                for k,v in value.items():frame[f'i{i}_physical_{k}']=v
            else:frame[f'i{i}_{name}']=value
        for name,value in prediction.items():frame[f'i{i}_wm_{name}']=cpu(value)
    final=mp.final_audit
    for k,value in final['parameters'].items():frame['final_parameters_'+k]=value
    for k,value in final['evaluation'].items():frame['final_physical_'+k]=value
    if mp.audit:
        bp=base(z0,baseline.new_tensor(final['evaluation']['applied_actions'][0:1]))
        for k,value in bp.items():frame['baseline_wm_'+k]=cpu(value)
    frame['initial_mean']=final['initial_mean'];frame['initial_std']=final['initial_std']
    frame['final_mean']=final['final_mean'];frame['final_std']=final['final_std']
    frame['baseline_parameters']=cpu(baseline);frame['latent0']=cpu(z0)
    frame['physical_beta']=np.asarray(mp.temperature if mp.temperature_definition=='inverse' else 1/mp.temperature)
    frame['physical_selected_action']=cpu(plan.action)
    if not reward_only:
        shadow=clone_for(p,dict(weight=.5,kappa=1.,eta=0.,fusion='original',final_value=False))
        shadow.audit_enabled=True;shadow.generator.set_state(inputs['generator_state'])
        hybrid=shadow.plan(z0,baseline,eval_mode=True,tracking_evaluator=evaluator,tracking_context=ctx)
        frame['original_hybrid_selected_action']=cpu(hybrid.action)
        for i,r in enumerate(shadow.audit):
            for k in ['physical_weights','hybrid_weights','mean','std','physical_scores','parameters','applied_actions']:
                frame[f'original_i{i}_{k}']=r[k]
        frame['original_final_mean']=cpu(hybrid.final_mean);frame['original_final_std']=cpu(hybrid.final_std)
        frame['original_selected_source']=np.asarray(hybrid.metrics['selected_source_code'])
    # Ten-step diagnostics have an explicitly identical rule AFTER the first
    # five controls: original fixed-reference Tracker with zero residual offset.
    long_status='not_available_without_triggered_elites'
    if not reward_only and mp.audit and plan.refined_path.horizon>=1.0:
        cfg=dict(evaluator.cfg,prediction_steps=10);long=TrackingTrajectoryEvaluator(cfg,control_dt=.1)
        longctx=long.context(runner.env.unwrapped_metadrive.agent,plan.refined_path,p.last_context.safety_context,.02,p.structured.controller)
        carrier=p.action_adapter.path_to_actions(plan.refined_path,runner.env.unwrapped_metadrive.agent,required_steps=11,control_dt=.1,device=p.device)
        if not torch.equal(carrier[:5],baseline[:5]):raise RuntimeError('Ten-step continuation changed committed prefix')
        longvalue=DecomposedValue(p.evaluator,10)
        for i,r in enumerate(mp.audit):
            params=carrier[None].expand(9,-1,-1).clone();params[1:,:5]=carrier.new_tensor(r['parameters'][:,:5])
            extended=long.evaluate(params,carrier,longctx)
            pred=longvalue(z0,carrier.new_tensor(extended['applied_actions'][1:]))
            for key,value in pred.items():frame[f'i{i}_wm10_{key}']=cpu(value)
            frame[f'i{i}_applied_actions10']=extended['applied_actions'][1:]
        long_status='5 committed offset controls then 5 common original-Tracker feedback controls; offline only'
    if digest(source_rng)!=digest(rng_capture()):
        rng_restore(source_rng)
        raise RuntimeError('Offline audit changed a global RNG; refusing contaminated source episode')
    # Private P0 sampler was never shared; even unused actor draws are forked.
    rng_restore(source_rng)
    if any(not torch.equal(source_rng[k],rng_capture()[k]) for k in ['cpu','cuda']):raise RuntimeError('WM audit contaminated Torch RNG')
    directory.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(directory/'candidates.npz',**frame)
    origin.update(reference=path_record(plan.refined_path),reference_hash=digest(path_record(plan.refined_path)),
        source_action=cpu(plan.action),post_generator=source_mp.generator.get_state().clone(),
        risk_triggered=bool(plan.metrics['mppi/native_search_active']),audit_iterations=len(mp.audit),
        long_continuation=long_status,reference_object=copy.deepcopy(plan.refined_path),initial_actors=runner.geometry.actors())
    atomic_torch(directory/'origin_state.pt',origin)
    save_json(directory/'origin.json',{k:v for k,v in origin.items() if k not in ['rng','generator','td_previous_mean','controller','prefix_actions','prefix_rewards','post_generator','reference_object']})
    save_json(directory/'road.json',runner.geometry.export())


def full_episode(runner,scene,directory,protocol,collect_origins=False,technical_steps=0):
    marker=directory/'episode.json'
    if marker.exists():return json.loads(marker.read_text())
    directory.mkdir(parents=True,exist_ok=True);obs=runner.reset(scene);actions=[];rewards=[];rows=[]
    runner.recorder=Recorder();done=False;step=0;risk_count=0;last_risk=-10000;origins=[]
    save_json(directory/'road.json',runner.geometry.export())
    while not done:
        step+=1
        eligible=collect_origins and (step in protocol['ordinary_steps'] or
            (step>=protocol['risk_min_step'] and risk_count<protocol['risk_origins_per_map'] and step-last_risk>=protocol['risk_spacing_steps']))
        origin=runner.capture(obs,actions,rewards,step) if eligible else None
        runner.mp.audit_enabled=False
        action,latency=runner.act(obs,t0=step==1);plan=runner.agent.last_plan
        risk=bool(plan.metrics.get('mppi/native_search_active',False))
        if eligible and (step in protocol['ordinary_steps'] or risk):
            target=directory/'origins'/f'{step:04d}';audit_origin(runner,origin,target)
            origins.append(dict(scene=scene,step=step,risk=risk,path=str(target.relative_to(runner.out))))
            if risk:risk_count+=1;last_risk=step
        obs,row,done=runner.step_row(obs,action,step=step,planning_ms=latency,tag=directory.parent.name)
        row.update(exp3_local_planning_ms=plan.metrics.get('mppi/exp3_local_planning_ms'),
            wm_candidates=plan.metrics.get('mppi/wm_evaluated_candidates'),
            wm_final_candidates=plan.metrics.get('mppi/exp3_extra_final_wm_candidates'),
            wm_rollout_ms=plan.metrics.get('mppi/wm_elite_rollout_ms'),
            wm_extra_final_ms=plan.metrics.get('mppi/exp3_extra_final_wm_ms'))
        rows.append(row);actions.append(action);rewards.append(row['environment_reward'])
        if technical_steps and step>=technical_steps and not done:break
        if step==1 or step%100==0:print('EPISODE',directory.parent.name,scene,step,'route',row['route_completion'],flush=True)
    save_rows(directory/'steps.jsonl.gz',rows)
    local_times=[r['exp3_local_planning_ms'] for r in rows if r['exp3_local_planning_ms'] is not None]
    result=dict(scenario=scene,length=len(rows),native_success=rows[-1]['native_success'],
        final_success=float(rows[-1]['native_success']),episode_crash=float(any(r['collision'] for r in rows)),
        episode_out_of_road=float(any(r['out_of_road'] for r in rows)),final_route_completion=rows[-1]['route_completion'],
        sum_cost=sum(r['safety_cost'] for r in rows),actual_discounted_return=sum(runner.gamma**i*r['environment_reward'] for i,r in enumerate(rows)),
        end_reason=rows[-1]['end_reason'],technical_cutoff=not done,**{'return':sum(rewards)},**summarize(rows),
        origins=origins,method_options=runner.options,
        local_mppi_p95_ms=float(np.percentile(local_times,95)) if local_times else None)
    apply_collision_failure(result);save_json(marker,result)
    print('FULL EPISODE COMPLETE',scene,directory.parent.name,'strict',result['final_success'],'origins',len(origins),flush=True)
    return result


def label_origin(runner,directory,output,protocol,*,first_iteration=True,five_step_only=False):
    marker=output/'labels.json'
    if marker.exists():return json.loads(marker.read_text())
    origin=torch.load(directory/'origin_state.pt',map_location='cpu',weights_only=False)
    with np.load(directory/'candidates.npz') as f:data={k:f[k] for k in f.files}
    if not origin['risk_triggered'] or not origin['audit_iterations']:
        save_json(marker,dict(scene=origin['scene'],step=origin['step'],available=False,reason='native_risk_not_triggered; no Top8 sampling was forced'));return None
    output.mkdir(parents=True,exist_ok=True);parameters=[data['baseline_parameters']]+list(data['i0_parameters'])
    baseline=data['baseline_parameters'];results=[];reused={}
    kinds=['sequence_feedback'] if five_step_only else ['sequence_feedback','first_action_common_physical']
    for candidate,params in enumerate(parameters):
        for label in kinds:
            first=np.asarray(params[0],np.float32);key=first.tobytes() if label=='first_action_common_physical' else np.asarray(params[:5],np.float32).tobytes()
            shared=(label,key)
            if shared in reused:
                results.append(dict(reused[shared],candidate=candidate,reused_from_candidate=reused[shared]['candidate']));continue
            obs,source=runner.restore(origin);runner.recorder=Recorder();rows=[];fixed=origin['reference_object']
            steps=5 if five_step_only else 10 if label=='sequence_feedback' else 20
            for step in range(1,steps+1):
                started=time.perf_counter()
                if step==1:command=first.copy()
                elif label=='sequence_feedback':
                    command=np.asarray(runner.agent.planner.structured.controller._track_path(runner.env.unwrapped_metadrive.agent,fixed)[0],np.float32)
                    if step<=5:command[0]=np.clip(command[0]+params[step-1,0]-baseline[step-1,0],-1,1)
                else:command,_=runner.act(obs)
                latency=1000*(time.perf_counter()-started)
                obs,row,done=runner.step_row(obs,command,step=step,planning_ms=latency,
                    reference=origin['reference'] if label=='sequence_feedback' else None,fixed=label=='sequence_feedback',tag=label)
                row.update(candidate_id=candidate,label_protocol=label,first_action_injected=step==1,
                    prediction_owner='Source Physical plan; candidate predictions in candidates.npz' if step==1 or label=='sequence_feedback' else 'Current common Physical continuation plan')
                rows.append(row)
                if done:break
            path=output/f'{label}_{candidate}.jsonl.gz';save_rows(path,rows)
            entry=dict(scene=origin['scene'],step=origin['step'],candidate=candidate,label=label,
                first_action=first.tolist(),source_state_verified=True,source_reference_verified=True,
                measured_windows=window_metrics(rows,windows=(5,) if five_step_only else (5,10) if label=='sequence_feedback' else (5,10,20),gamma=runner.gamma),
                raw_path=str(path.relative_to(runner.out)),reused_from_candidate=None)
            results.append(entry);reused[shared]=entry
        print('ACTUAL LABEL',origin['scene'],origin['step'],'candidate',candidate,flush=True)
    save_json(marker,dict(scene=origin['scene'],step=origin['step'],available=True,risk=True,
        protocols=(['sequence_feedback: 5 candidate feedback offsets'] if five_step_only else
                   ['sequence_feedback:5 candidate feedback offsets then common fixed-Tracker tail to10',
                    'first_action_common_physical:one intervention then freshly replanned Physical policy to20']),
        candidate_count=len(parameters),unique_real_branches=len(reused),results=results))
    return results
