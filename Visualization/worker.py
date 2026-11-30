"""Render fixed-map rollouts; isolated process per method/batch for GPU cleanup."""
from __future__ import annotations
import argparse,csv,fcntl,hashlib,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault('SDL_VIDEODRIVER','dummy')
os.environ.setdefault('PYTHONUNBUFFERED','1')
import numpy as np
import torch
from omegaconf import OmegaConf
import evaluate_model_suite as suite
from common.seed import set_seed
from evaluation_pairing import snapshot
from tools.run_native_ablation100 import make_paired_env,atomic_json,atomic_csv
from Visualization.rendering import visual_config,DualView,StreamingGIF

METHODS={'TDMPC2':None,'A_lattice':'world_model','B_lattice_sac':'world_model_residual_rl',
         'C_lattice_mppi':'lattice_mppi','D_lattice_sac_mppi':'full_mpr_mpc',
         'E_wm_elite_mppi':'full_mpr_mpc'}


def sha(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):result.update(block)
    return result.hexdigest()


def export_index(directory):
    records=[json.loads(p.read_text()) for p in directory.glob('scene_*.json')]
    records.sort(key=lambda r:r['episode'])
    if records:atomic_csv(directory/'index.csv',records)
    atomic_json(directory/'progress.json',dict(completed=len(records),expected=100,
        strict_success=sum(r['strict_success'] for r in records),failures=sum(not r['strict_success'] for r in records),
        reference_mismatches=sum(r.get('reference_matches') is False for r in records),
        last_scene=records[-1]['scenario'] if records else None))


def load_reference(method,wm_terminal,weight=.5):
    if method=='TDMPC2':
        base=ROOT/'logs/benchmark/tdmpc2_original_selected100_20261123_194006'
        label='E_tdmpc2_original'
    elif method=='E_wm_elite_mppi':
        base=ROOT/'logs/benchmark/wm_elite_fixed100_20261126_000804'
        label='C_full_return_lambda0p5' if wm_terminal else 'B_reward_lambda'+format(weight,'.6g').replace('.','p')
    else:
        base=ROOT/'reports/selected_run';label=method
    with (base/'episodes.csv').open() as f:
        rows={int(r['scenario']):r for r in csv.DictReader(f) if r['configuration']==label}
    if len(rows)!=100:raise RuntimeError(f'Expected original 100 reference rows: {base}/{label}')
    return base,rows


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--method',choices=METHODS,required=True)
    ap.add_argument('--start-index',type=int,default=0)
    ap.add_argument('--count',type=int,default=100)
    ap.add_argument('--output-root',type=Path,default=ROOT/'Visualization')
    ap.add_argument('--frame-stride',type=int,default=2)
    ap.add_argument('--e-weight',type=float,default=.5)
    ap.add_argument('--e-terminal-q',action='store_true')
    ap.add_argument('--smoke-steps',type=int,default=0)
    args=ap.parse_args()
    if args.frame_stride<1 or args.count<1 or args.start_index<0:ap.error('Invalid batch/frame controls')
    if args.e_weight not in (.25,.5,1.) or (args.e_terminal_q and args.e_weight!=.5):
        ap.error('E must use one of the existing evaluated WM protocols')
    torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    release=json.loads((ROOT/'models/manifest.json').read_text())
    checkpoint=ROOT/release['checkpoint']
    if sha(checkpoint)!=release['checkpoint_sha256']:raise RuntimeError('Checkpoint checksum mismatch')
    payload=json.loads((ROOT/release['scenarios']).read_text());scenes=payload['scenarios'] if isinstance(payload,dict) else payload
    if len(scenes)!=100 or len(set(scenes))!=100:raise RuntimeError('Need the same 100 unique scenes')
    chosen=scenes[args.start_index:args.start_index+args.count]
    directory=args.output_root.resolve()/args.method;directory.mkdir(parents=True,exist_ok=True)
    lock=(directory/'.worker.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    source,reference=load_reference(args.method,args.e_terminal_q,args.e_weight)
    policy_sha=release['checkpoint_sha256']
    policy_checkpoint=str(checkpoint)
    if args.method=='TDMPC2':
        native_manifest=json.loads((source/'manifest.json').read_text())
        policy_checkpoint=native_manifest['checkpoint'];policy_sha=native_manifest['checkpoint_sha256']
        if sha(policy_checkpoint)!=policy_sha:raise RuntimeError('Original TD-MPC2 checkpoint changed')
    expected=dict(method=args.method,scenarios=scenes,frame_stride=args.frame_stride,
        wm_weight=args.e_weight if args.method.startswith('E_') else None,
        wm_terminal_q=args.e_terminal_q if args.method.startswith('E_') else False,
        policy_checkpoint=policy_checkpoint,state_checkpoint_sha256=policy_sha,seed=int(release['test_seed']),
        code_sha256={name:sha(Path(__file__).parent/name) for name in ['worker.py','rendering.py']},
        smoke_steps=args.smoke_steps,resolution=[1280,704],control_dt=.1,
        strict_success='arrival AND no collision throughout episode',
        execution='verified_recorded_actions' if args.method=='TDMPC2' else 'frozen_policy_closed_loop')
    manifest=directory/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())!=expected:
        raise RuntimeError(f'Refusing to mix visualization protocols: {manifest}')
    atomic_json(manifest,expected)
    raw=OmegaConf.load(ROOT/release['profile'])
    raw.seed=int(release['test_seed']);raw.work_dir=str(directory);raw.checkpoint=str(checkpoint)
    raw.enable_wandb=raw.save_video=raw.save_agent=False
    effective,cfg=suite._make_cfg(raw,release['version'],checkpoint,scenes)
    visual_config(cfg.metadrive['simulator'])
    effective.metadrive=cfg.metadrive
    effective.evaluation_stack=METHODS[args.method] or 'original_tdmpc2_recorded_actions'
    if args.method.startswith('E_'):effective.wm_elite=dict(weight=args.e_weight,include_terminal_q=args.e_terminal_q)
    OmegaConf.save(effective,directory/'config.yaml')
    OmegaConf.save(OmegaConf.create(cfg.metadrive),directory/'environment.yaml')
    references={int(p.stem):json.loads(p.read_text())['hashes'] for p in (ROOT/'reports/selected_run/initial_states').glob('*.json')}
    observed={};set_seed(cfg.seed)
    env=make_paired_env(cfg,directory,args.method,references,observed,factory=suite.make_env)
    agent=None
    view=DualView(args.method,wm_weight=args.e_weight if args.method.startswith('E_') else None,terminal_q=args.e_terminal_q)
    try:
        if args.method!='TDMPC2':
            agent=suite._make_agent(cfg,env);state=agent.load(checkpoint)
            suite._apply_evaluation_stack(agent.planner,METHODS[args.method],state)
            agent.set_global_step(max(agent.global_env_step,agent.planner.mppi_start_step));agent.eval()
            if args.method.startswith('E_'):
                from wm_elite_mppi.local_mppi import WMEliteMPPI
                p=agent.planner;old=p.local_mppi
                wm=OmegaConf.to_container(OmegaConf.load(ROOT/'wm_elite_mppi/config.yaml').wm_elite,resolve=True)
                wm.update(weight=args.e_weight,include_terminal_q=args.e_terminal_q)
                p.local_mppi=WMEliteMPPI(old.evaluator,p.mppi_cfg,horizon=old.horizon,
                    action_dim=old.action_dim,device=old.device,wm_cfg=wm)
        for scene in chosen:
            episode=scenes.index(scene)+1;record_path=directory/f'scene_{scene}.json'
            if record_path.exists():
                record=json.loads(record_path.read_text());gif=directory/record['gif']
                if gif.exists() and gif.stat().st_size>100:
                    print(f'SKIP {args.method} {episode:03d}/100 scene={scene}',flush=True);continue
                raise RuntimeError(f'Journal exists but GIF is missing: {record_path}')
            print(f'START {args.method} {episode:03d}/100 scene={scene}',flush=True)
            replay=[]
            if agent is None:
                replay=[json.loads(line) for line in (source/'steps'/f'{scene}.jsonl').read_text().splitlines()]
                if len(replay)!=int(reference[scene]['length']):raise RuntimeError('Incomplete original TD-MPC2 action trace')
            seed=(cfg.seed+scene)%2**32
            if agent is not None:agent.planner.reset(seed=seed)
            set_seed(seed);view.clear();obs=env.reset(seed=scene)
            if tuple(obs.shape)!=(259,):raise RuntimeError('Graphics changed the state observation')
            partial=directory/f'{episode:03d}_seed{scene}.partial.gif'
            writer=StreamingGIF(partial)
            done=False;step=0;total=cost=discounted=0.;crash=offroad=False;info={};last_plan=None
            started=time.perf_counter();actions=[]
            trace=directory/f'scene_{scene}.steps.jsonl'
            try:
                writer.append(view.frame(env,None,scene=scene,episode=episode,step=0,reward=0.,cost=0.,
                    crash=False,offroad=False,info={},done=False,action=[0.,0.]),0.)
                with trace.open('w') as stream:
                    while not done:
                        if agent is None:action=np.asarray(replay[step]['executed_action'],dtype=np.float32)
                        else:
                            action=agent.act(obs,t0=step==0,eval_mode=True);last_plan=agent.last_plan
                        obs,reward,done,info=env.step(action);reward=float(reward)
                        collision=any(bool(info.get(k,False)) for k in ('crash','crash_vehicle','crash_object','crash_building','crash_human','crash_sidewalk'))
                        outside=bool(info.get('out_of_road',False));crash|=collision;offroad|=outside
                        discounted+=.995**step*reward;total+=reward;cost+=float(info.get('cost',0.));step+=1
                        if replay:
                            old=replay[step-1]
                            if not np.isclose(reward,old['reward'],atol=1e-6,rtol=0) or not np.isclose(float(info.get('route_completion',0)),old['route_completion'],atol=1e-7,rtol=0):
                                raise RuntimeError(f'Original TD-MPC2 transition replay mismatch: scene={scene},step={step}')
                            if done!=(step==len(replay)) and not args.smoke_steps:raise RuntimeError('TD-MPC2 replay termination mismatch')
                        executed=np.asarray(action.detach().cpu() if torch.is_tensor(action) else action,dtype=float).tolist()
                        stream.write(json.dumps(dict(step=step,action=executed,reward=reward,cost=float(info.get('cost',0)),
                            route_completion=float(info.get('route_completion',0)),speed=float(env.unwrapped_metadrive.agent.speed),
                            crash=collision,out_of_road=outside))+'\n')
                        technical=bool(args.smoke_steps and step>=args.smoke_steps and not done)
                        if technical:done=True;info=dict(info,end_reason='technical_preview_cutoff')
                        if step%args.frame_stride==0 or done:
                            writer.append(view.frame(env,last_plan,scene=scene,episode=episode,step=step,reward=total,cost=cost,
                                crash=crash,offroad=offroad,info=info,done=done,action=executed),step*.1)
                        if step==1 or step%100==0:
                            print(f'PROGRESS {args.method} scene={scene} step={step} route={float(info.get("route_completion",0)):.3f}',flush=True)
                writer.close()
            except BaseException:
                try:writer.close()
                except Exception:pass
                raise
            strict=bool(info.get('success',0)) and not crash
            status='preview' if args.smoke_steps else 'success' if strict else 'failure'
            from PIL import Image
            with Image.open(partial) as check:
                if check.size!=(1280,704) or check.n_frames!=writer.frames:
                    raise RuntimeError('GIF frame count/resolution verification failed')
            gif=directory/f'{episode:03d}_seed{scene}_{status}.gif';partial.replace(gif)
            native_success=int(bool(info.get('success',0)))
            old=reference[scene]
            comparison=dict(strict_success=(int(strict)==int(float(old['final_success']))),
                native_success=(native_success==int(float(old['native_success']))),
                crash=(int(crash)==int(float(old['episode_crash']))),
                out_of_road=(int(offroad)==int(float(old['episode_out_of_road']))),
                length=(step==int(old['length'])),
                route_completion=bool(np.isclose(float(info.get('route_completion',0)),float(old['final_route_completion']),atol=1e-7,rtol=0)),
                episode_return=bool(np.isclose(total,float(old['return']),atol=1e-5,rtol=0)))
            record=dict(method=args.method,episode=episode,scenario=scene,gif=gif.name,frames=writer.frames,
                length=step,native_success=native_success,strict_success=int(strict),crash=int(crash),out_of_road=int(offroad),
                route_completion=float(info.get('route_completion',0)),episode_return=total,discounted_return=discounted,
                safety_cost=cost,end_reason=str(info.get('end_reason','')),technical_preview=bool(args.smoke_steps),
                reference_matches=bool(all(comparison.values())) if not args.smoke_steps else None,
                reference_comparison=comparison,wall_seconds=time.perf_counter()-started)
            atomic_json(record_path,record);export_index(directory)
            print(f'SAVED {args.method} scene={scene} strict_success={int(strict)} reference_matches={record["reference_matches"]} GIF={gif}',flush=True)
    finally:
        view.clear();env.close();export_index(directory)

if __name__=='__main__':main()
