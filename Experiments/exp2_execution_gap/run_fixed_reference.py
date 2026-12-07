"""True MetaDrive branches after exact action-prefix AND policy-call replay."""
import gzip,json,time
from pathlib import Path
import numpy as np
import torch
from common.seed import set_seed
from evaluation_pairing import snapshot,digest
from tools.run_native_ablation100 import make_paired_env
from Experiments.common.io import METHODS,save_json,state,policy_history,path_record,clean,read_steps,atomic_csv
from Experiments.common.model_factory import raw_config,make_agent,suite,attach_mppi
from Experiments.common.geometry_metrics import SceneGeometry
from Experiments.common.telemetry import Recorder,summarize

def actor_geometry(actors):
    # MetaDrive assigns transient IDs and may enumerate actors in ID order.
    return sorted(json.dumps({k:v for k,v in actor.items() if k!='id'},sort_keys=True) for actor in actors)


def run(out,scenarios,all_scenes,protocol,smoke=False,methods=METHODS,reuse_baseline=False):
    origin_steps=protocol['fixed_reference']['origin_steps'];map_count=protocol['fixed_reference']['map_count']
    planned=[(scene,step) for scene in scenarios if all_scenes.index(scene)<map_count for step in origin_steps]
    coverage=[];metrics=[]
    for scene,origin_step in planned:
        origin_path=out/'exp2/origins'/f'{scene}_{origin_step}.json'
        if not origin_path.exists():
            coverage.append(dict(scenario=scene,origin_step=origin_step,available=False,reason='source_terminated_or_short_test_before_origin'));continue
        origin=json.loads(origin_path.read_text());ref=origin['reference']
        if float(ref['horizon'])<1.5:
            coverage.append(dict(scenario=scene,origin_step=origin_step,available=False,reason='reference_does_not_cover_window_plus_forecast'));continue
        destination=out/'exp2/fixed_reference_pairs'/f'{scene}_{origin_step}';destination.mkdir(parents=True,exist_ok=True)
        marker=destination/'pair.json'
        if marker.exists():
            previous=json.loads(marker.read_text());metrics.extend(previous['metrics']);coverage.append(previous['coverage']);continue
        source=read_steps(out/origin['telemetry_path']);branches={};checks={}
        if reuse_baseline:
            baseline=json.loads((destination/'baseline_reuse.json').read_text())
            checks[methods[0]]=baseline['checks']
            branches[methods[0]]=read_steps(destination/f'{methods[0]}.jsonl.gz')
        for method in methods[1:] if reuse_baseline else methods:
            release,checkpoint,effective,cfg=raw_config(destination,all_scenes)
            set_seed(cfg.seed);refs={int(p.stem):json.loads(p.read_text())['hashes'] for p in (out/'initial_states').glob('*.json')}
            observed={};env=make_paired_env(cfg,destination,method,refs,observed,factory=suite.make_env)
            try:
                # Both prefixes reconstruct the SAME baseline policy history.
                agent=make_agent(cfg,env,'A_lattice_sac',checkpoint)
                seed=(cfg.seed+scene)%2**32;agent.planner.reset(seed=seed);set_seed(seed);obs=env.reset(seed=scene)
                for i,row in enumerate(source[:origin_step-1]):
                    selected=agent.act(obs,t0=i==0,eval_mode=True).detach().cpu().numpy()
                    if not np.allclose(selected,row['command_action'],atol=1e-6,rtol=0):
                        raise RuntimeError(f'Prefix policy mismatch {scene}/{origin_step}/{i+1}')
                    obs,reward,done,info=env.step(np.asarray(row['applied_action'],np.float32))
                    if done:raise RuntimeError('Prefix unexpectedly terminated before origin')
                    if not np.isclose(float(reward),row['environment_reward'],atol=1e-6,rtol=0):
                        raise RuntimeError('Prefix reward mismatch')
                current=snapshot(env,obs)
                if current['hashes']!=origin['snapshot']['hashes'] or policy_history(agent)!=origin['policy_history']:
                    save_json(destination/f'{method}_mismatch.json',dict(expected=origin,actual=current,history=policy_history(agent)))
                    raise RuntimeError('Cannot prove identical target state/RNG/policy history; refusing fixed-reference experiment')
                # Generate ONCE at the common origin, then freeze the actual path.
                agent.act(obs,t0=origin_step==1,eval_mode=True)
                fixed=agent.last_plan.refined_path
                if digest(path_record(fixed))!=origin['reference_hash']:
                    raise RuntimeError('Fixed SAC reference is not bit-identical')
                if policy_history(agent)!=origin['post_plan_history']:raise RuntimeError('Post-planning history mismatch')
                checks[method]=dict(hashes=current['hashes'],reference_hash=digest(path_record(fixed)),
                                    policy_history=policy_history(agent))
                p=agent.planner
                if method==methods[1]:
                    attach_mppi(p,method)
                    p.local_mppi.reset(seed=seed)
                geometry=SceneGeometry(env);save_json(destination/f'{method}_road.json',geometry.export())
                checks[method]['initial_actors']=geometry.actors()
                if reuse_baseline:
                    baseline_check=checks[methods[0]]
                    current_check=checks[method]
                    if (any(current_check[k]!=baseline_check[k] for k in ('hashes','reference_hash','policy_history'))
                        or actor_geometry(current_check['initial_actors'])!=actor_geometry(baseline_check['initial_actors'])):
                        raise RuntimeError(f'Fixed-reference start differs from saved A: {scene}/{origin_step}')
                rec=Recorder();rows=[]
                for step in range(1,protocol['fixed_reference']['secondary_steps']+1):
                    vehicle=env.unwrapped_metadrive.agent;pre=state(vehicle);started=time.perf_counter()
                    # The real original Tracker on the fixed path, not a reset
                    # virtual t=0 speed/position from the old action adapter.
                    nominal=np.asarray(p.structured.controller._track_path(vehicle,fixed)[0],np.float32)
                    command=nominal;selected_sequence=prediction=None;diagnostic={}
                    if method==methods[1]:
                        baseline=p.action_adapter.path_to_actions(fixed,vehicle,required_steps=p.horizon+1,control_dt=p.control_dt,device=p.device)
                        baseline[0]=torch.as_tensor(nominal,device=baseline.device)
                        width,wheelbase,steering=p._vehicle_geometry(vehicle)
                        safety=p.safety.context(p.structured.planner,vehicle,width=width,wheelbase=wheelbase,max_steering=steering)
                        ctx=p.tracking_evaluator.context(vehicle,fixed,safety,p.control_dt/5,p.structured.controller)
                        result=p.local_mppi.plan(p.evaluator.encode(obs),baseline,eval_mode=True,
                            tracking_evaluator=p.tracking_evaluator,tracking_context=ctx)
                        command=result.action.detach().cpu().numpy();selected_sequence=clean(result.selected_sequence)
                        prediction=clean(result.selected_consequence['positions']);diagnostic={'mppi/'+k:v for k,v in result.metrics.items()}
                        diagnostic['mppi/local_planning_time_ms']=result.metrics['planning_time_ms']
                    elapsed=1000*(time.perf_counter()-started)
                    obs,reward,done,info=env.step(command)
                    row=rec.row(env,pre,None,command,command,info,reward,done,geometry,scene=scene,method=method,step=step,
                        perturbation=dict(kind='nominal',severity=0.,nominal_action=nominal.tolist()),planning_ms=elapsed,
                        reference=ref,fixed=True,selected_sequence=selected_sequence,predicted_xy=prediction,metrics=diagnostic)
                    row.update(origin_step=origin_step,global_pre_time=(origin_step+step-2)*.1,global_post_time=(origin_step+step-1)*.1)
                    rows.append(row)
                    if done:break
                with gzip.open(destination/f'{method}.jsonl.gz','wt') as stream:
                    for row in rows:stream.write(json.dumps(row,allow_nan=False)+'\n')
                branches[method]=rows
            finally:
                env.close()
                # Planner providers contain bound-method cycles; do not retain
                # 300 loaded networks across the formal local-pair study.
                import gc
                if 'agent' in locals():del agent
                if 'p' in locals():del p
                gc.collect();torch.cuda.empty_cache()
        pair_metrics=[]
        for window in [protocol['fixed_reference']['primary_steps'],protocol['fixed_reference']['secondary_steps']]:
            common=min(window,*(len(rows) for rows in branches.values()))
            for method,rows in branches.items():
                own=rows[:window];summary=summarize(own);common_summary=summarize(own[:common])
                pair_metrics.append(dict(method=method,scenario=scene,origin_step=origin_step,window_steps=window,
                    valid_steps=len(own),common_valid_steps=common,early_terminated=bool(len(own)<window and own[-1]['done']),
                    collision=any(r['collision'] for r in own),out_of_road=any(r['out_of_road'] for r in own),
                    state_pair_verified=True,reference_pair_verified=True,
                    travelled_distance=float(sum(np.linalg.norm(np.array([r['post']['x'],r['post']['y']])-np.array([r['pre']['x'],r['pre']['y']])) for r in own)),
                    **summary,**{'common_'+k:v for k,v in common_summary.items()}))
        covered=dict(scenario=scene,origin_step=origin_step,available=True,reason='exact_prefix_and_policy_reconstruction')
        save_json(marker,dict(metrics=pair_metrics,coverage=covered,checks=checks,
            fixed_reference=ref,reference_frozen=True,no_SAC_calls_inside_window=True,
            baseline_first_control='actual original tracker feedback; future proposal carrier from unchanged adapter'))
        metrics.extend(pair_metrics);coverage.append(covered)
        print('FIXED PAIR VERIFIED',scene,origin_step,'actual steps', {k:len(v) for k,v in branches.items()},flush=True)
    atomic_csv(out/'exp2/origin_coverage.csv',coverage)
    if metrics:atomic_csv(out/'exp2/fixed_reference_metrics.csv',metrics)
    save_json(out/'exp2/fixed_reference_coverage.json',dict(planned=len(planned),available=sum(r['available'] for r in coverage),
        unique_available_maps=len({r['scenario'] for r in coverage if r['available']}),technical_smoke=smoke,
        formal_coverage_target_met=sum(r['available'] for r in coverage)>=100 and len({r['scenario'] for r in coverage if r['available']})>=30,
        selection='First 50 pre-registered maps; decision steps 50/150/250; include early-termination unavailability'))
