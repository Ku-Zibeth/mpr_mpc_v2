"""Dense measured closed loops with post-planning steering perturbations."""
from pathlib import Path
import gzip,json,time
import numpy as np
import torch
from omegaconf import OmegaConf
from common.seed import set_seed
from evaluation_pairing import snapshot,digest
from evaluation_success import apply_collision_failure
from tools.run_native_ablation100 import make_paired_env
from Experiments.common.io import ROOT,save_json,state,path_record,policy_history,clean
from Experiments.common.model_factory import raw_config,make_agent,suite
from Experiments.common.geometry_metrics import SceneGeometry
from Experiments.common.telemetry import Recorder,summarize
from Experiments.exp5_robustness.perturbation_wrapper import ControlPerturbationWrapper

def unit_id(task):return f"{task['method']}__{task['kind']}_{task['severity']:g}__r{task['noise_seed']}"

def run_task(out,task,scenarios,all_scenes,protocol,smoke=False):
    unit=unit_id(task);experiment='exp2' if task['kind']=='nominal' else 'exp5'
    directory=out/experiment/'telemetry'/unit;directory.mkdir(parents=True,exist_ok=True)
    completed=out/'completed'/unit;completed.mkdir(parents=True,exist_ok=True)
    release,checkpoint,effective,cfg=raw_config(out,all_scenes)
    cfg.seed=protocol['seed']
    set_seed(cfg.seed)
    refs={int(p.stem):json.loads(p.read_text())['hashes'] for p in (out/'initial_states').glob('*.json')}
    observed={};env=make_paired_env(cfg,directory,unit,refs,observed,factory=suite.make_env)
    try:
        agent=make_agent(cfg,env,task['method'],checkpoint)
        OmegaConf.save(effective,out/'effective_configs'/f'{unit}.yaml')
        for index,scene in enumerate(scenarios,1):
            marker=completed/f'{scene}.json'
            if marker.exists():
                old=json.loads(marker.read_text())
                if all((out/old[k]).is_file() for k in ['telemetry_path','trajectory_path','road_geometry_path']):
                    print('SKIP',unit,scene,flush=True);continue
                raise RuntimeError('Completed journal has missing raw telemetry/trajectory/geometry')
            episode_seed=(cfg.seed+scene)%2**32;agent.planner.reset(seed=episode_seed);set_seed(episode_seed)
            obs=env.reset(seed=scene);geometry=SceneGeometry(env)
            geometry_path=out/experiment/'road_geometry'/unit/f'{scene}.json';exported=geometry.export();save_json(geometry_path,exported)
            geometry_hash=geometry.initial_fingerprint(exported)
            if geometry_hash!=json.loads((out/'initial_states'/f'{scene}.json').read_text())['geometry_hash']:
                raise RuntimeError('Initial road/vehicle/obstacle body geometry mismatch; refusing paired execution')
            perturb=ControlPerturbationWrapper(task['kind'],task['severity'],scenario_seed=scene,test_seed=cfg.seed,noise_repeat_seed=task['noise_seed'])
            rec=Recorder(protocol['control_dt']);rows=[];total=discounted=cost=0.;done=False;step=0;crash=offroad=False
            path=directory/f'{scene}.jsonl.gz';temporary=path.with_suffix('.partial.gz')
            origin_steps=protocol['fixed_reference']['origin_steps'] if all_scenes.index(scene)<protocol['fixed_reference']['map_count'] else []
            with gzip.open(temporary,'wt') as stream:
                while not done:
                    pre=state(env.unwrapped_metadrive.agent)
                    origin=None
                    if task['kind']=='nominal' and task['method']=='A_lattice_sac' and step+1 in origin_steps:
                        origin=dict(scenario=scene,origin_step=step+1,snapshot=snapshot(env,obs),policy_history=policy_history(agent))
                    started=time.perf_counter();command=agent.act(obs,t0=step==0,eval_mode=True)
                    planning_ms=1000*(time.perf_counter()-started);plan=agent.last_plan
                    command=command.detach().cpu().numpy().copy();applied,noise=perturb.apply(command)
                    if origin is not None:
                        origin.update(reference=path_record(plan.refined_path),reference_hash=digest(path_record(plan.refined_path)),
                                      telemetry_path=str(path.relative_to(out)),post_plan_history=policy_history(agent))
                        p=agent.planner
                        probe_context=p.tracking_evaluator.context(env.unwrapped_metadrive.agent,plan.refined_path,
                            p.last_context.safety_context,.02,p.structured.controller)
                        probe=p.tracking_evaluator.evaluate(plan.refined_actions[None],plan.refined_actions,probe_context)
                        origin['physical_reference_risk_trigger']=bool(probe['native_line_cost'][0]>0 or probe['road_cost'][0]>0 or probe['obstacle_cost'][0]>0)
                        origin['probe_definition']='read-only original physical baseline evaluation for category coverage; not an enabled MPPI field'
                        save_json(out/'exp2/origins'/f'{scene}_{step+1}.json',origin)
                    obs,reward,done,info=env.step(applied);step+=1
                    if smoke and step>=60 and not done:done=True;info=dict(info,end_reason='technical_smoke_cutoff')
                    row=rec.row(env,pre,plan,command,applied,info,reward,done,geometry,scene=scene,
                        method=task['method'],step=step,perturbation=noise,planning_ms=planning_ms)
                    stream.write(json.dumps(row,allow_nan=False)+'\n');rows.append(row)
                    total+=float(reward);discounted+=.995**(step-1)*float(reward);cost+=float(info.get('cost',0))
                    crash|=row['collision'];offroad|=row['out_of_road']
                    if step==1 or step%100==0:print(f'[{unit}] [{index}/{len(scenarios)}] scene={scene} step={step} route={row["route_completion"]:.3f}',flush=True)
            temporary.replace(path)
            trajectory_path=out/experiment/'trajectories'/unit/f'{scene}.npz';trajectory_path.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(trajectory_path,positions=np.asarray([[r['pre']['x'],r['pre']['y']] for r in rows]+[[rows[-1]['ego_x'],rows[-1]['ego_y']]]),
                times=np.arange(step+1)*.1,actions=np.asarray([r['applied_action'] for r in rows]),
                total_planning_ms=np.asarray([r['total_planning_ms'] for r in rows]),
                mppi_planning_ms=np.asarray([r['mppi']['local_planning_time_ms'] for r in rows],dtype=float))
            result=dict(configuration=task['method'],method=task['method'],scenario=scene,episode=all_scenes.index(scene)+1,
                test_seed=cfg.seed,episode_seed=episode_seed,condition=task['kind'],severity=task['severity'],noise_seed=task['noise_seed'],
                technical_smoke=bool(smoke),length=step,end_reason=str(info.get('end_reason','')),
                final_success=float(info.get('success',0)),episode_crash=float(crash),episode_out_of_road=float(offroad),
                final_route_completion=float(info.get('route_completion',0)),sum_cost=cost,
                **{'return':total},actual_discounted_return=discounted,timeout=float(bool(info.get('truncated',False))),
                duration=step*.1,route_progress_rate=(rows[-1]['route_completion']-rows[0]['route_completion'])/max(step*.1,1e-6),
                telemetry_path=str(path.relative_to(out)),trajectory_path=str(trajectory_path.relative_to(out)),
                road_geometry_path=str(geometry_path.relative_to(out)),initial_hashes=observed[scene],initial_geometry_hash=geometry_hash,
                **summarize(rows))
            apply_collision_failure(result);save_json(marker,result)
            print('SAVED',unit,scene,'strict',result['final_success'],'crash',int(crash),'offroad',int(offroad),flush=True)
    finally:env.close()
