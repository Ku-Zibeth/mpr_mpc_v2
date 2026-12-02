"""Select physical cost weights on development starts; evaluate a locked rule policy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import multiprocessing as mp
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from Experiments.common.io import atomic_csv, read_steps, save_json, sha
from Experiments.exp3_weight_search import run as prior
from planning.tracking_evaluator import TrackingTrajectoryEvaluator

OLD = ROOT/'logs/exp3/joint_weights_sweep_20261201'
DEV = ROOT/'logs/exp3/targeted_fusion_20261201'
GRID = {
    'Smooth': dict(correction=.075, steering_rate=.025),
    'TrackSmooth': dict(terminal_lateral=1.20, heading=.30, correction=.06, steering_rate=.02),
    'Clearance': dict(road=23., obstacle=24., native_contact=22., correction=.06, steering_rate=.02),
}
FIELDS = ('discounted_return','lateral_error_rms','heading_error_rms','lateral_jerk_rms',
          'steering_rate_rms','body_clearance','mean_geometry_risk','cost','crash','out_of_road')
LIMITS = dict(discounted_return=.02,lateral_error_rms=.002,lateral_jerk_rms=.5,
              body_clearance=.01, mean_geometry_risk=.001,cost=.002,crash=0.,out_of_road=0.)
HIGH = {'discounted_return','body_clearance'}
BASELINE = {'mppi_disabled': True}


def register(out):
    inputs = [*Path(__file__).parent.glob('*.py'), ROOT/'planning/tracking_evaluator.py',
              ROOT/'planning/local_mppi.py', ROOT/'Experiments/exp3/scoring/local_mppi.py',
              ROOT/'Experiments/exp3/evaluation/collect.py',
              ROOT/'profiles/selected.yaml', ROOT/'models/wm200k_rl300k.pt',
              OLD/'protocol.json', OLD/'locked_weight.json', OLD/'closed_episodes.csv',
              DEV/'protocol.json']
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in inputs if not p.name.startswith('test_')}
    path = out/'protocol.json'
    if path.exists():
        config = prior.load(path)
        if hashes!=config['sha256']:
            raise RuntimeError('Protocol sources changed. Use a new run directory.')
        return config
    old=prior.load(OLD/'protocol.json')
    if any(hashes[p]!=old['sha256'][p] for p in ('profiles/selected.yaml','models/wm200k_rl300k.pt')):
        raise RuntimeError('Model/profile do not match the historical controls')
    config = dict(sha256=hashes, origins=prior.load(DEV/'protocol.json')['origins'],
        development_maps=old['development_scenes'], regression_scenes=old['confirmation_scenes'],
        grid={name:dict(physical_cost_weights=TrackingTrajectoryEvaluator.resolve_cost_weights(weights))
              for name,weights in GRID.items()},
        hybrid=prior.load(OLD/'locked_weight.json')['options'], limits=LIMITS,
        order='Strict arrival without any collision: Lattice+SAC < Rules <= R025; exact ties disclosed as ties.',
        selection='Require minimum 15 map comparisons in each window, no added native events, and practical non-inferiority to P0 and R025. Minimize normalized tracking/comfort/return distance to R025, then prefer lower jerk and risk. Lock before new complete episodes.',
        design='Tune on the disjoint development maps. Reuse complete historical P0/R025 controls on the same 24 regression maps with exact reset verification. No optimization using regression outcomes.',
        **prior.BOOTSTRAP)
    save_json(path,config)
    return config


class RulesRunner(prior.Runner):
    def reset(self, scene, options=None):
        opts=self.options if options is None else options
        self.agent.planner.allow_mppi=not opts.get('mppi_disabled',False)
        return super().reset(scene,options)

    def act(self, obs, t0=False):
        action,latency=super().act(obs,t0)
        plan=self.agent.last_plan
        if plan.stage.use_mppi==self.options.get('mppi_disabled',False):
            raise RuntimeError('Evaluation stack mismatch')
        if 'physical_cost_weights' in self.options and plan.metrics.get('mppi/wm_evaluated_candidates',0)!=0:
            raise RuntimeError('The physical comparator queried learned candidate scores')
        return action,latency


def work(out,config,phase,rows,locked):
    arena=config['development_maps'] if phase=='development' else config['regression_scenes']
    runner=RulesRunner(out,arena,prior.P0)
    try:
        for row in rows:
            scene=row['scene']
            if phase=='development':
                step=row['step']
                target=out/'paired/development'/str(scene)/str(step)
                opts={'P0':prior.P0,'R025':config['hybrid'],**config['grid']}
                prior.paired_origin(runner,Path(row['origin']),target,config,opts,mode='fixed')
            else:
                for name,option in [('LatticeSAC',BASELINE),('Rules',config['grid'][locked])]:
                    runner.options=option
                    prior.full_episode(runner,scene,out/'closed'/name/str(scene),config)
            save_json(out/'progress'/phase/f'{scene}.json',row)
            print(phase,'DONE',scene,flush=True)
    finally:
        runner.close()


def dispatch(out,config,phase,rows,locked,jobs):
    pending=[r for r in rows if not (out/'progress'/phase/f"{r['scene']}.json").exists()]
    if not pending:
        return
    save_json(out/'status.json',dict(stage=phase,planned=len(rows),pending_at_start=len(pending),locked=locked))
    slots=min(jobs,len(pending))
    with ProcessPoolExecutor(max_workers=slots,mp_context=mp.get_context('spawn')) as pool:
        tasks=[pool.submit(work,out,config,phase,pending[i::slots],locked) for i in range(slots)]
        for task in tasks:
            task.result()


def develop(out,config):
    data=[]
    for marker in (out/'paired/development').glob('*/*/results.json'):
        pair=prior.load(marker)
        rows={b['method']:read_steps(out/b['raw_path']) for b in pair['branches']}
        common_reference=rows['P0'][0]['reference_trajectory']
        if not pair['initial_state_reference_rng_verified'] or any(
            not r['action_mapping_verified'] or r['reference_trajectory']!=common_reference
            for trace in rows.values() for r in trace):
            raise RuntimeError(f'Invalid paired state/reference: {marker}')
        for window in (10,20):
            valid={b['method'] for b in pair['branches'] if any(x['window']==window for x in b['metrics'])}
            for name in config['grid'].keys() & valid:
                for ref in {'P0','R025'} & valid:
                    a,b=rows[name][:window],rows[ref][:window]
                    count=min(len(a),len(b))
                    x,y=prior.measured(a[:count]),prior.measured(b[:count])
                    aa,bb=prior.measured(a),prior.measured(b)
                    columns={k:aa[k]-bb[k] if k in ('discounted_return','cost','crash','out_of_road') else x[k]-y[k] for k in FIELDS}
                    data.append(dict(scenario=pair['scenario'],name=name,reference=ref,window=window,**columns))
    atomic_csv(out/'development_pairs.csv',data)
    stats=[]
    for (name,ref,window) in sorted(set((r['name'],r['reference'],r['window']) for r in data)):
        group=[r for r in data if (r['name'],r['reference'],r['window'])==(name,ref,window)]
        stats.append(dict(name=name,reference=ref,window=window,**{k:prior.interval(group,k,config) for k in FIELDS}))
    save_json(out/'development_statistics.json',stats)
    candidates=[]
    details={}
    for name in config['grid']:
        group=[r for r in stats if r['name']==name]
        violations=[dict(reference=r['reference'],window=r['window'],metric=k)
                    for r in group for k,limit in config['limits'].items()
                    if r[k]['maps']<15 or r[k]['mean']*(-1 if k in HIGH else 1)>limit]
        closeness=np.mean([abs(r[k]['mean'])/config['limits'][k]
               for r in group if r['reference']=='R025'
               for k in ('discounted_return','lateral_error_rms','lateral_jerk_rms','body_clearance')])
        details[name]=dict(violations=violations,normalized_distance=float(closeness))
        if len(group)==4 and not violations:
            candidates.append((closeness,
                np.mean([r['lateral_jerk_rms']['mean'] for r in group]),
                np.mean([r['mean_geometry_risk']['mean'] for r in group]),name))
    best=min(candidates)[-1] if candidates else None
    save_json(out/'locked_rules.json',dict(method=best,options=config['grid'].get(best),diagnostics=details))
    return best


def summarize(out,config):
    rows=[]
    for method,path,name in [('LatticeSAC',out,'LatticeSAC'),('Rules',out,'Rules'),('P0',OLD,'P0'),('R025',OLD,'R025')]:
        for scene in config['regression_scenes']:
            file=path/'closed'/name/str(scene)/'episode.json'
            if file.exists():
                row=prior.load(file)
                if row['technical_cutoff']:
                    raise RuntimeError('Truncated episode in regression result')
                rows.append(dict(row,method=method,historic=path==OLD))
    atomic_csv(out/'regression_episodes.csv',rows)
    bymap={}
    for row in rows:
        bymap.setdefault(row['scenario'],{})[row['method']]=row
    groups=[g for g in bymap.values() if len(g)==4]
    if not groups:
        return
    metrics=('final_success','episode_crash','episode_out_of_road','final_route_completion',
             'actual_discounted_return','sum_cost','lateral_error_rms','heading_error_rms',
             'lateral_jerk_rms','steering_rate_rms','body_clearance_minimum','total_planning_p95_ms')
    summary={m:{k:float(np.mean([g[m][k] for g in groups])) for k in metrics} for m in ('LatticeSAC','Rules','P0','R025')}
    comparisons=[]
    for ref in ('LatticeSAC','P0','R025'):
        records=[dict(scenario=g['Rules']['scenario'],**{k:g['Rules'][k]-g[ref][k] for k in metrics}) for g in groups]
        for k in metrics:
            comparisons.append(dict(reference=ref,metric=k,**prior.interval(records,k,config)))
    matched=len(groups)==len(config['regression_scenes'])
    middle=summary['LatticeSAC']['final_success']<summary['Rules']['final_success']<summary['R025']['final_success']
    save_json(out/'regression_statistics.json',dict(maps=len(groups),complete=matched,strict_order=middle,
        means=summary,differences=comparisons, per_scene=[
            dict(scenario=g['Rules']['scenario'],**{f'{m}_strict_success':r['final_success'] for m,r in g.items()})
            for g in groups]))
    lines=['# Pure Physical Rule MPPI', '',
           f'Common paired maps: {len(groups)} / {len(config["regression_scenes"])}', '',
           '| Method | Strict success | Collision | OOR | Route completion | Discounted return | Lateral RMSE (m) | Lateral jerk RMS |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,m in summary.items():
        lines.append(f"| {name} | {m['final_success']:.2%} | {m['episode_crash']:.2%} | {m['episode_out_of_road']:.2%} | "
                     f"{m['final_route_completion']:.2%} | {m['actual_discounted_return']:.3f} | "
                     f"{m['lateral_error_rms']:.5f} | {m['lateral_jerk_rms']:.3f} |")
    lines.extend(['',f'Observed strict success ordering on paired maps: {middle}.',
                  'P0 and R025 use saved episodes, with matched reset hashes. Timing was measured in different runs and is descriptive.',
                  'See regression_statistics.json for map-paired confidence intervals and scene-level outcomes.'])
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--jobs',type=int,default=3)
    p.add_argument('--stage',choices=('all','development','summarize'),default='all')
    a=p.parse_args()
    if a.jobs<1:
        p.error('--jobs must be positive')
    out=a.output_dir.resolve()
    out.mkdir(parents=True,exist_ok=True)
    lock=(out/'.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    config=register(out)
    if a.stage=='summarize':
        summarize(out,config)
        return
    dispatch(out,config,'development',config['origins'],None,a.jobs)
    decision=out/'locked_rules.json'
    selected=prior.load(decision)['method'] if decision.exists() else develop(out,config)
    if a.stage=='development' or selected is None:
        save_json(out/'status.json',dict(stage='development_complete',locked=selected))
        return
    for scene in config['regression_scenes']:
        target=out/'initial_states'/f'{scene}.json'
        source=OLD/'initial_states'/target.name
        if target.exists() and sha(target)!=sha(source):
            raise RuntimeError(f'Previous initial state provenance mismatch for {scene}')
        if not target.exists():
            shutil.copyfile(source,target)
    dispatch(out,config,'regression',[dict(scene=s) for s in config['regression_scenes']],selected,a.jobs)
    summarize(out,config)
    save_json(out/'status.json',dict(stage='complete',locked=selected))


if __name__=='__main__':
    main()
