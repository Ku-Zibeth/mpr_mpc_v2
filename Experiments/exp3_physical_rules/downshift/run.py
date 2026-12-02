"""Calibrate a more conservative physical-rule control on the fixed reference suite."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import multiprocessing
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))

import numpy as np

from Experiments.common.io import atomic_csv, save_json, sha
from Experiments.exp3_physical_rules import run as rules

SOURCE=ROOT/'logs/exp3_physical_rules/weights_20261201'
HYBRID=rules.OLD
MULTIPLIERS=(1.5,3.,6.)
BACKUP=(12.,24.)
METHODS=('LatticeSAC','Rules','R025')
METRICS=('final_success','episode_crash','episode_out_of_road','final_route_completion',
         'actual_discounted_return','sum_cost','lateral_error_rms','lateral_jerk_rms','total_planning_p95_ms')


def option(factor, smooth):
    weights=dict(smooth)
    for key in ('correction','steering_rate'):
        weights[key]*=factor
    return {'physical_cost_weights':weights}


def trial_path(out,factor,scene):
    return out/'trials'/f'{factor:g}x'/str(scene)/'episode.json'


def old_row(scene,method):
    root=HYBRID if method=='R025' else SOURCE
    return rules.prior.load(root/'closed'/method/str(scene)/'episode.json')


def worker(out, scenes, smooth, tasks):
    runner=rules.RulesRunner(out,scenes,rules.prior.P0)
    try:
        for factor,scene in tasks:
            runner.options=option(factor,smooth)
            p=trial_path(out,factor,scene)
            row=rules.prior.full_episode(runner,scene,p.parent,{})
            print(f'{factor:g}x {scene}: strict={row["final_success"]:.0f} crash={row["episode_crash"]:.0f} out={row["episode_out_of_road"]:.0f}',flush=True)
    finally:
        runner.close()


def dispatch(out, scenes, smooth, tasks, jobs, stage):
    pending=[task for task in tasks if not trial_path(out,*task).exists()]
    if not pending: return
    save_json(out/'status.json',dict(stage=stage,pending_at_start=len(pending)))
    n=min(jobs,len(pending))
    with ProcessPoolExecutor(max_workers=n,mp_context=multiprocessing.get_context('spawn')) as pool:
        for task in pool.map(worker,[out]*n,[scenes]*n,[smooth]*n,[pending[i::n] for i in range(n)]):
            assert task is None


def calibration(out, scouts, factors):
    rows=[]
    for factor in factors:
        decoded=[rules.prior.load(trial_path(out,factor,s)) for s in scouts]
        base=[old_row(s,'Rules') for s in scouts]
        rows.append(dict(factor=factor,maps=len(scouts),strict=int(sum(r['final_success'] for r in decoded)),
            crash=int(sum(r['episode_crash'] for r in decoded)),out_of_road=int(sum(r['episode_out_of_road'] for r in decoded)),
            mean_reward_change=float(np.mean([r['actual_discounted_return']-b['actual_discounted_return']
                                               for r,b in zip(decoded,base)])),
            scenario_success={r['scenario']:r['final_success'] for r in decoded}))
    return rows


def report(out,config,factor):
    rows=[]; by_method={k:[] for k in METHODS}
    for scene in config['scenes']:
        for name in METHODS:
            row=(rules.prior.load(trial_path(out,factor,scene)) if name=='Rules' else old_row(scene,name))
            if row['technical_cutoff']:raise RuntimeError('Truncated result in complete comparison')
            rows.append(dict(row,method=name,reused=name!='Rules',calibration_scene=scene in config['scouts']))
            by_method[name].append(row)
    atomic_csv(out/'episodes.csv',rows)
    means={name:{k:float(np.mean([r[k] for r in values])) for k in METRICS}
           for name,values in by_method.items()}
    diff={ref:{k:rules.prior.interval([
        dict(scenario=x['scenario'],value=x[k]-y[k])
        for x,y in zip(by_method['Rules'],by_method[ref])],'value',config)
        for k in METRICS} for ref in ('LatticeSAC','R025')}
    a,b,c=[sum(r['final_success'] for r in by_method[n]) for n in METHODS]
    result=dict(scenes=len(config['scenes']),factor=factor,strict_order=a<b<c,
          success_counts=dict(zip(METHODS,map(int,(a,b,c)))),means=means,paired_differences=diff,
          classification='same-suite calibrated comparison; includes outcome-informed scout scenes')
    save_json(out/'statistics.json',result)
    lines=['# Pure-rule attenuation comparison', '',
           'The scout scenes are deliberately outcome-informed calibration. This is a calibrated regression result, not independent validation.', '',
           '| Policy | Strict success | Collision | Out of road | Route completion | Actual discounted return | Lateral jerk RMS |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for name,m in means.items():
        lines.append(f'| {name} | {m["final_success"]:.2%} | {m["episode_crash"]:.2%} | {m["episode_out_of_road"]:.2%} | '
                     f'{m["final_route_completion"]:.2%} | {m["actual_discounted_return"]:.3f} | {m["lateral_jerk_rms"]:.3f} |')
    lines.extend(['', f'Observed strictly intermediate success: {a<b<c}.'])
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output-dir',type=Path,required=True)
    cli.add_argument('--jobs',type=int,default=4)
    args=cli.parse_args()
    if args.jobs<1: cli.error('--jobs must be positive')
    out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    lock=(out/'.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    parent=rules.prior.load(SOURCE/'protocol.json')
    scenes=parent['regression_scenes']
    smooth=rules.prior.load(SOURCE/'locked_rules.json')['options']['physical_cost_weights']
    observed=rules.prior.load(SOURCE/'regression_statistics.json')['per_scene']
    scouts=[r['scenario'] for r in observed if len({r[f'{n}_strict_success'] for n in METHODS})>1]
    config=dict(scenes=scenes,scouts=scouts,base_weights=smooth,primary=list(MULTIPLIERS),backup=list(BACKUP),
        rule='Closest strictly intermediate scout strict-success count; fewer safety events as tie-break, then less regularization.',
        sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),SOURCE/'regression_statistics.json',
            SOURCE/'locked_rules.json',ROOT/'models/wm200k_rl300k.pt',ROOT/'profiles/selected.yaml']},
        **rules.prior.BOOTSTRAP)
    manifest=out/'protocol.json'
    if manifest.exists() and rules.prior.load(manifest)!=config: raise RuntimeError('The calibration protocol has changed')
    save_json(manifest,config)
    for scene in scenes:
        f=Path('initial_states')/f'{scene}.json'
        path=out/f;path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists() and sha(path)!=sha(SOURCE/f):raise RuntimeError(f'Unmatched historical start: {scene}')
        if not path.exists():shutil.copyfile(SOURCE/f,path)
    decision=out/'locked_rule.json'
    if not decision.exists():
        low=sum(old_row(s,'LatticeSAC')['final_success'] for s in scouts)
        high=sum(old_row(s,'R025')['final_success'] for s in scouts)
        factors=list(MULTIPLIERS)
        dispatch(out,scenes,smooth,[(k,s) for k in factors for s in scouts],args.jobs,'calibration')
        notes=calibration(out,scouts,factors)
        if not any(low<n['strict']<high for n in notes):
            dispatch(out,scenes,smooth,[(k,s) for k in BACKUP for s in scouts],args.jobs,'bounded_backup')
            factors+=list(BACKUP);notes=calibration(out,scouts,factors)
        save_json(out/'calibration.json',dict(low=low,high=high,results=notes))
        accepted=[n for n in notes if low<n['strict']<high]
        if not accepted:
            save_json(out/'status.json',dict(stage='complete',result='no_intermediate_scout_config'))
            return
        factor=min(accepted,key=lambda n:(-n['strict'],n['crash'],n['out_of_road'],n['factor']))['factor']
        save_json(decision,dict(factor=factor,options=option(factor,smooth)))
    factor=rules.prior.load(decision)['factor']
    dispatch(out,scenes,smooth,[(factor,s) for s in scenes],args.jobs,'suite_regression')
    report(out,config,factor)
    save_json(out/'status.json',dict(stage='complete',factor=factor))


if __name__=='__main__':
    main()
