"""Fresh paired Exp3 for the two retained planners."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import multiprocessing as mp
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

import evaluate_model_suite
import numpy as np
from omegaconf import OmegaConf
import torch

from Experiments.common.io import save_json, sha
from Experiments.exp3.evaluation.collect import full_episode, label_origin
from Experiments.exp3.evaluation.engine import Runner
from Experiments.exp3.evaluation.paired import paired_origin
from Experiments.exp3.mechanism_followup.run import capture
from Experiments.exp3_weight_search.run import load

DEFAULT=ROOT/'logs/exp3/retained_retest_20261202'


def protocol(out,jobs,count):
    paths=[ROOT/'profiles/selected.yaml',ROOT/'profiles/retained_mppi.yaml',ROOT/'models/wm200k_rl300k.pt',
           ROOT/'planning/tracking_evaluator.py',ROOT/'planning/local_mppi.py',ROOT/'planning/coordinator.py',
           ROOT/'Experiments/exp3_weight_search/objective.py',ROOT/'Experiments/exp3_physical_rules/planner.py',
           *[Path(__file__).with_name(n) for n in ('retest.py','retest_report.py')],
           *sorted((ROOT/'Experiments/exp3/evaluation').glob('*.py'))]
    identity={str(p.relative_to(ROOT)):sha(p) for p in paths}
    if identity['models/wm200k_rl300k.pt']!=load(ROOT/'models/manifest.json')['checkpoint_sha256']:
        raise RuntimeError('Model changed')
    presets=OmegaConf.to_container(OmegaConf.load(ROOT/'profiles/retained_mppi.yaml'),resolve=True)
    result=dict(scenes=np.random.default_rng(20261202).choice(
        np.arange(8_500_000,8_600_000),size=count,replace=False).tolist(),
        methods={'Physical':presets['physical'],'Hybrid':presets['hybrid']}, jobs=jobs,
        sha256=identity, seed=20261127, gamma=.995, bootstrap_samples=5000,
        bootstrap_seed=20261202, permutation_samples=20000,
        capture_rule='One origin on each registered map, first active native Physical search at step >=25. No replacements.',
        label='Same actual five feedback actions, native termination retained.',
        near_physical_logit_gap=.00216, wm_reward_gap=.01, actual_tie=1e-4,
        local_windows=[10,20], local_main=['lateral_error_rms','lateral_jerk_rms','body_clearance','discounted_return'],
        closed_main=['final_success','actual_discounted_return'],
        interpretation='Physical and Hybrid differ in rule weights as well as WM scoring; fixed-reference contrast is between retained controllers.')
    p=out/'protocol.json'
    if p.exists() and load(p)!=result:
        raise RuntimeError('Registered protocol changed; resume with original settings')
    save_json(p,result)
    return result


def worker(out,config,scenes,stage):
    methods=config['methods']
    runner=Runner(out,config['scenes'],methods['Physical'])
    try:
        for scene in scenes:
            if stage=='candidate':
                entry=capture(runner,scene,out/'sources/retest'/str(scene),reward_only=True)
                if entry['available']:
                    origin=out/entry['path']
                    state=torch.load(origin/'origin_state.pt',map_location='cpu',weights_only=False)
                    runner.replay_with_policy(state)
                    label_origin(runner,origin,out/'labels/retest'/str(scene)/f"{entry['step']:04d}",
                                 config,five_step_only=True)
            else:
                entry=load(out/'sources/retest'/str(scene)/'capture.json')
                if entry['available']:
                    path=out/entry['path']
                    runner.options=methods['Physical']
                    paired_origin(runner,path,out/'paired'/str(scene)/f"{entry['step']:04d}",
                                  config,methods,mode='fixed')
                for name,opts in methods.items():
                    runner.options=opts
                    full_episode(runner,scene,out/'closed'/name/str(scene),config)
            save_json(out/'progress'/stage/f'{scene}.json',dict(scene=scene))
            print(stage,'COMPLETE',scene,flush=True)
    finally:
        runner.close()


def dispatch(out,cfg,stage):
    pending=[s for s in cfg['scenes'] if not (out/'progress'/stage/f'{s}.json').exists()]
    if not pending:return
    save_json(out/'status.json',dict(stage=stage,pending_at_start=len(pending),total=len(cfg['scenes'])))
    n=min(cfg['jobs'],len(pending))
    with ProcessPoolExecutor(max_workers=n,mp_context=mp.get_context('spawn')) as pool:
        for task in pool.map(worker,[out]*n,[cfg]*n,[pending[i::n] for i in range(n)],[stage]*n):
            assert task is None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,default=DEFAULT)
    p.add_argument('--stage',choices=['prepare','all','analyze'],default='all')
    p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--scenario-count',type=int,default=16)
    args=p.parse_args()
    if args.jobs<1 or not 2<=args.scenario_count<=100:p.error('Invalid jobs/scenario count')
    out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    lock=(out/'.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cfg=protocol(out,args.jobs,args.scenario_count)
    if args.stage=='prepare':return
    from Experiments.exp3.retest_report import information, performance, publish
    try:
        if args.stage=='all':dispatch(out,cfg,'candidate')
        info=information(out,cfg)
        print('LAYER1',info,flush=True)
        if args.stage=='all':dispatch(out,cfg,'paired')
        scores=performance(out,cfg)
        publish(out,cfg,info,scores)
        save_json(out/'status.json',dict(stage='complete',maps=len(cfg['scenes'])))
    except BaseException as error:
        save_json(out/'status.json',dict(stage='incomplete',error=repr(error)))
        raise


if __name__=='__main__':
    main()
