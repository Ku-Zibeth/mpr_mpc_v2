"""Frozen-model planning/execution and steering robustness research protocol."""
from __future__ import annotations
import argparse,concurrent.futures,fcntl,importlib.metadata,json,os,platform,subprocess,sys,threading
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import evaluate_model_suite as suite  # establish the retained vendored runtime
import torch
from omegaconf import OmegaConf
from common.seed import set_seed
from tools.run_native_ablation100 import make_paired_env
from Experiments.common.io import METHODS,sha,save_json
from Experiments.common.model_factory import raw_config,configure_inference

def fingerprints():
    paths=list((ROOT/'Experiments').rglob('*.py'))+[ROOT/'Experiments/config.yaml']
    paths+=list((ROOT/'planning').glob('*.py'))+list((ROOT/'wm_elite_mppi').glob('*.py'))+[ROOT/'profiles/selected.yaml',ROOT/'env/env.py']
    return {str(p.relative_to(ROOT)):sha(p) for p in paths}

def jobs_for(args,protocol):
    tasks=[]
    for method in args.methods:
        tasks.append(dict(method=method,kind='nominal',severity=0.,noise_seed=1))
    if args.experiment!='exp2':
        for method in args.methods:
            for kind in args.perturbations:
                for level in args.severity_levels:
                    index=['nominal','mild','moderate','severe'].index(level)
                    if not index:continue
                    for seed in (args.noise_seeds if kind=='noise' else [1]):
                        tasks.append(dict(method=method,kind=kind,severity=protocol['perturbations'][kind][index],noise_seed=seed))
    return tasks

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment',choices=['exp2','exp5','all'],default='all')
    p.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS))
    p.add_argument('--scenario-file',type=Path,default=ROOT/'scenarios/selected100.json')
    p.add_argument('--scenario-count',type=int,default=100)
    p.add_argument('--perturbations',nargs='+',choices=['gain','noise','delay'],default=['gain','noise','delay'])
    p.add_argument('--severity-levels',nargs='+',choices=['nominal','mild','moderate','severe'],default=['nominal','mild','moderate','severe'])
    p.add_argument('--noise-seeds',nargs='+',type=int,default=[1])
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--resume',action='store_true');p.add_argument('--smoke',action='store_true')
    p.add_argument('--plot-only',action='store_true');p.add_argument('--jobs',type=int,default=1)
    p.add_argument('--skip-fixed-reference',action='store_true')
    p.add_argument('--worker-task',type=Path,help=argparse.SUPPRESS)
    args=p.parse_args();out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    configure_inference()
    if args.worker_task:
        from Experiments.exp2_execution_gap.run_closed_loop import run_task
        manifest=json.loads((out/'manifest.json').read_text())
        if manifest['code_sha256']!=fingerprints():raise RuntimeError('Experimental code changed during run')
        payload=json.loads(args.worker_task.read_text())
        run_task(out,payload,manifest['scenarios'],manifest['all_protocol_scenarios'],manifest['protocol'],manifest['smoke'])
        return
    if args.plot_only:
        manifest=json.loads((out/'manifest.json').read_text())
        from Experiments.common.statistics import analyze
        from Experiments.plotting.figures import plot_all
        analyze(out,manifest['protocol']);plot_all(out,manifest)
        return
    if args.jobs not in (1,2) or args.scenario_count<1:p.error('Use 1-2 jobs and positive scenario-count')
    if len(set(args.methods))!=len(args.methods) or len(set(args.noise_seeds))!=len(args.noise_seeds):p.error('Duplicate methods/noise seeds')
    protocol=OmegaConf.to_container(OmegaConf.load(ROOT/'Experiments/config.yaml'),resolve=True)
    payload=json.loads(args.scenario_file.read_text());all_scenes=payload['scenarios'] if isinstance(payload,dict) else payload
    if len(set(all_scenes))!=len(all_scenes) or any(type(x) is not int or x<0 for x in all_scenes):p.error('Scenarios must be unique nonnegative integers')
    if args.scenario_count>len(all_scenes):p.error('scenario-count exceeds available distinct scenarios')
    scenarios=all_scenes[:min(2,args.scenario_count) if args.smoke else args.scenario_count]
    release=json.loads((ROOT/'models/manifest.json').read_text());model=ROOT/release['checkpoint']
    expected=dict(protocol=protocol,scenarios=scenarios,all_protocol_scenarios=all_scenes,smoke=args.smoke,
        checkpoint_sha256=sha(model),profile_sha256=sha(ROOT/'profiles/selected.yaml'),code_sha256=fingerprints(),
        methods=args.methods,experiment=args.experiment,perturbations=args.perturbations,
        severity_levels=args.severity_levels,noise_seeds=args.noise_seeds,skip_fixed_reference=args.skip_fixed_reference,
        jobs=args.jobs)
    if expected['checkpoint_sha256']!=release['checkpoint_sha256']:raise RuntimeError('Frozen model mismatch')
    lock=(out/'.run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    marker=out/'manifest.json'
    if marker.exists():
        if not args.resume:raise FileExistsError('Use --resume or a new output directory')
        old=json.loads(marker.read_text())
        for key,value in expected.items():
            if old.get(key)!=value:raise RuntimeError(f'Resume protocol changed: {key}')
    else:
        versions={name:importlib.metadata.version(name) for name in ['torch','metadrive-simulator','numpy','matplotlib','scipy','shapely']}
        save_json(marker,expected|dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT).decode().strip(),
            worktree=subprocess.check_output(['git','status','--short'],cwd=ROOT).decode(),python=platform.python_version(),versions=versions,
            float32_matmul_precision=torch.get_float32_matmul_precision(),torch_threads=torch.get_num_threads(),
            perturbation_formulas=dict(gain='clip((1-s)*u0,-1,1)',noise='clip(u0+sigma*z,-1,1)',delay='FIFO with neutral initial steering'),
            inference='fixed-scene regression/mechanism study; not independent generalization'))
    manifest=json.loads(marker.read_text())
    for path in ['exp2','exp5','effective_configs','tasks','completed','initial_states']:(out/path).mkdir(exist_ok=True)
    save_json(out/'scenarios.json',dict(scenarios=scenarios));save_json(out/'protocol.json',protocol)
    schema=dict(time_alignment='row pre_time=(step-1)*0.1; plan at pre state; post_time=step*0.1; reference evaluated at same post time',
        acceleration='real world velocity finite difference /dt, projected at mean heading; jerk difference of aligned interval accelerations, first jerk null',
        tracking='continuous segment projection in local arc window, never nearest discrete vertex',
        clearance='actual body OBB Euclidean separation / negative SAT penetration; cones use native RADIUS; raw route union, negative max exterior perimeter distance at <=0.1m sampling',
        geometry_risk='exp(-max(clearance,0)/ego_width)+max(-clearance,0)/ego_width, summed once for road and nearest actor; separate from MPC objective',
        native_clearance='MPPI native Bullet line/sidewalk box SAT diagnostic only; NOT minimum distance to all actors',
        baseline_mppi='null when module disabled; absence of actors -> null actor clearance, never fabricated zero',
        observer_effect='read-only geometry/timing outside planning timer; perturbation has an independent RNG',
        limitations='geometry is planar footprint evaluation, not a formal reachable-set or safety guarantee')
    save_json(out/'data_dictionary.json',schema)
    tasks=jobs_for(args,protocol);print('PROTOCOL: nominal shared by exp2/exp5; conditions',len(tasks),'maps',len(scenarios),
        'complete episodes',len(tasks)*len(scenarios),'technical smoke',args.smoke,flush=True)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    _,_,_,cfg=raw_config(out,all_scenes);set_seed(cfg.seed)
    refs={int(q.stem):json.loads(q.read_text())['hashes'] for q in (ROOT/'reports/selected_run/initial_states').glob('*.json')}
    refs.update({int(q.stem):json.loads(q.read_text())['hashes'] for q in (out/'initial_states').glob('*.json')})
    observed={};env=make_paired_env(cfg,out,'preflight',refs,observed,factory=suite.make_env)
    try:
        from evaluation_pairing import snapshot
        for i,scene in enumerate(scenarios,1):
            set_seed((scene+cfg.seed)%2**32);obs=env.reset(seed=scene)
            from Experiments.common.geometry_metrics import SceneGeometry
            initial=snapshot(env,obs)
            initial['geometry_hash']=SceneGeometry(env).initial_fingerprint()
            save_json(out/'initial_states'/f'{scene}.json',initial)
            print('PAIRED PREFLIGHT',i,'/',len(scenarios),scene,flush=True)
    finally:env.close()
    live={};live_lock=threading.Lock()
    def execute(task):
        from Experiments.exp2_execution_gap.run_closed_loop import unit_id
        uid=unit_id(task);path=out/'tasks'/f'{uid}.json';save_json(path,task)
        command=[sys.executable,'-u',str(Path(__file__).resolve()),'--output-dir',str(out),'--worker-task',str(path)]
        with (out/'tasks'/f'{uid}.log').open('a') as stream:
            process=subprocess.Popen(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
            with live_lock:live[uid]=process
            try:
                for line in process.stdout:
                    stream.write(line);stream.flush();print(f'[{uid}] {line.rstrip()}',flush=True)
                code=process.wait()
            finally:
                with live_lock:live.pop(uid,None)
        if code:raise RuntimeError(f'Worker failed: {uid}; inspect {out/"tasks"/(uid+".log")}')
        print('CONDITION COMPLETE',uid,flush=True)
    nominal=[t for t in tasks if t['kind']=='nominal'];perturbed=[t for t in tasks if t['kind']!='nominal']
    def stage(items):
        # Submit only the active window. A failed worker must not leave all
        # remaining conditions running before the exception reaches the UI.
        todo=iter(items)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
            pending={pool.submit(execute,t) for t in [next(todo,None) for _ in range(args.jobs)] if t is not None}
            try:
                while pending:
                    ready,pending=concurrent.futures.wait(pending,return_when=concurrent.futures.FIRST_COMPLETED)
                    for future in ready:future.result()
                    for _ in ready:
                        task=next(todo,None)
                        if task is not None:pending.add(pool.submit(execute,task))
            except BaseException:
                with live_lock:
                    for process in live.values():process.terminate()
                for future in pending:future.cancel()
                raise
    stage(nominal)
    from Experiments.exp2_execution_gap.select_cases import label_origins
    label_origins(out,protocol)
    if args.experiment!='exp5' and not args.skip_fixed_reference and set(args.methods)==set(METHODS):
        from Experiments.exp2_execution_gap.run_fixed_reference import run
        run(out,scenarios,all_scenes,protocol,args.smoke)
    stage(perturbed)
    from Experiments.common.statistics import analyze
    from Experiments.plotting.figures import plot_all
    analyze(out,protocol);plot_all(out,manifest)
    print('COMPLETE:',out/'FINAL_REPORT.md',flush=True)

if __name__=='__main__':main()
