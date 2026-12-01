from pathlib import Path
import csv,json,platform,subprocess,importlib.metadata,datetime
import numpy as np
import torch
from omegaconf import OmegaConf
from Experiments.common.io import ROOT,sha,save_json


def code_hashes():
    files=list((ROOT/'Experiments/exp3').rglob('*.py'))+[ROOT/'Experiments/exp3/config.yaml']
    for name in ['planning','wm_elite_mppi','residual_rl','lattice','env','Experiments/common']:
        files+=list((ROOT/name).glob('*.py'))
    files+=[ROOT/'profiles/selected.yaml',ROOT/'agent.py']
    return {str(p.relative_to(ROOT)):sha(p) for p in files}


def prepare(out,resume):
    protocol=OmegaConf.to_container(OmegaConf.load(ROOT/'Experiments/exp3/config.yaml'),resolve=True)
    release=json.loads((ROOT/'models/manifest.json').read_text());checkpoint=ROOT/release['checkpoint']
    hashes=code_hashes();expected=dict(protocol=protocol,checkpoint_sha256=sha(checkpoint),profile_sha256=sha(ROOT/release['profile']),code_sha256=hashes)
    if expected['checkpoint_sha256']!=release['checkpoint_sha256']:raise RuntimeError('Original model SHA mismatch')
    marker=out/'manifest.json'
    if marker.exists():
        if not resume:raise FileExistsError('Existing experiment: use --resume; historical data will not be overwritten')
        old=json.loads(marker.read_text())
        for key,value in expected.items():
            if old[key]!=value:raise RuntimeError(f'Exp3 resume mismatch: {key}')
        return old
    state=torch.load(checkpoint,map_location='cpu',weights_only=False);meta=state['metadata']
    train=meta.get('training_scene_range');used=set();sources=[]
    def visit(value):
        if not isinstance(value,dict):return
        for key,item in value.items():
            if key in ('scenarios','scene_ids','scenario_ids','all_protocol_scenarios') and isinstance(item,list):used.update(x for x in item if type(x) is int)
            elif key in ('scenario','scene','scenario_seed','scenario_id') and type(item) is int:used.add(item)
            elif isinstance(item,dict):visit(item)
    for directory in ['scenarios','reports','logs','wm_elite_mppi']:
        for p in (ROOT/directory).rglob('*.json'):
            if p.stem.isdecimal():used.add(int(p.stem))
            if not any(token in p.name for token in ['scenario','manifest','split','development']):continue
            if p.stat().st_size>3_000_000:continue
            try:visit(json.loads(p.read_text()));sources.append(dict(path=str(p.relative_to(ROOT)),sha256=sha(p)))
            except (ValueError,OSError):continue
    if train:used.update(range(int(train['start_seed']),int(train['start_seed'])+int(train['num_scenarios'])))
    historical=json.loads((ROOT/'scenarios/selected100.json').read_text());historical=historical['scenarios'] if isinstance(historical,dict) else historical
    rng=np.random.default_rng(protocol['split_seed']);splits={}
    for name,start,key in [('development',7100000,'development_maps'),('validation',7200000,'validation_maps'),('test',7300000,'test_maps')]:
        registered=ROOT/'Experiments/exp3/splits'/f'{name}.json'
        if registered.exists():
            scenes=json.loads(registered.read_text())['scenarios']
            if len(scenes)!=protocol[key]:raise RuntimeError('Cannot change pre-registered scene count')
        else:
            pool=np.array([i for i in range(start,start+100000) if i not in used])
            scenes=rng.choice(pool,size=protocol[key],replace=False).tolist()
        splits[name]=scenes;used.update(scenes)
    splits['regression']=historical
    for name,scenes in splits.items():
        obj=dict(scenarios=scenes,pre_registered_before_outcomes=True,purpose=name)
        save_json(ROOT/'Experiments/exp3/splits'/f'{name}.json',obj);save_json(out/'splits'/f'{name}.json',obj)
    save_json(out/'audit/prior_scene_registry.json',dict(observed_scene_count=len(used),sources=sources,
        recorded_training_scene_range=train,validation_scene_ids=meta.get('validation_scene_ids'),
        limitation='Disjoint from recorded model training and observable local history; deleted/unrecorded earlier experiments cannot be audited.'))
    versions={n:importlib.metadata.version(n) for n in ['torch','metadrive-simulator','numpy','scipy','matplotlib','shapely']}
    manifest=expected|dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT).decode().strip(),
        worktree=subprocess.check_output(['git','status','--short'],cwd=ROOT).decode(),python=platform.python_version(),versions=versions,
        splits=splits,training_scene_range=train,independence='Disjoint from recorded training and available local scene registries; not a proof about deleted history',
        inferencing=dict(float32_matmul_precision='high',torch_threads=1,dt=.1),
        scope='Outcome selection uses development then validation only. Test remains untouched until a protocol-qualified method is locked.')
    save_json(marker,manifest)
    processes=subprocess.check_output(['ps','-eo','pid,etime,args'],text=True)
    overlap=[line for line in processes.splitlines() if 'Experiments/run_suite.py' in line and 'ps -eo' not in line]
    save_json(out/'audit/resource_overlap.json',dict(recorded_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        existing_experiment_processes=overlap,not_interrupted=True,
        timing_scope='Shared workstation; simultaneous runs can inflate BOTH studies latency. Do not claim uncontended real-time performance.'))
    historical_summary=[]
    source=ROOT/'logs/benchmark/wm_elite_fixed100_20261126_000804/summary.csv'
    if source.exists():
        for row in csv.DictReader(source.open()):historical_summary.append({k:row.get(k) for k in ['configuration','episodes','success','crash','out_of_road','route_completion','reward','actual_discounted_return','planning_p95_ms','action_change_rate_vs_original']})
    save_json(out/'audit/historical_results.json',historical_summary)
    text=f'''# Experiment 3 initial audit\n\nHEAD `{manifest['commit']}`; checkpoint SHA `{expected['checkpoint_sha256']}`. Existing uncommitted Experiments directory is preserved; production files/weights are not edited.\n\n## Actual implementation\n\nPhysical Top-8 from 64+1 Gaussian candidates, 4 iterations, AR(1), ±0.08 steering, 5 physical steps, original feedback Tracker and native road costs. WM receives feedback-applied controls; sampled parameters still update the distribution. Original Hybrid uses lambda=0.5, five decoded discounted rewards plus actor-mean/full-ensemble terminal Q; softmax combines original physical logits with guarded within-elite Z-score. Final Baseline/Mean/Best Sample selection remains physical. The default WM module YAML is reward-only: full-Q is explicitly enabled for P1.\n\n## Existing paired historical evidence\n\n{json.dumps(historical_summary,indent=2)}\n\nThese fixed 100 maps are regression/development history, never a new independent test. Physical strict success was 90%; lambda=.5 reward-only 89%; full-Q 90%. This is limited/no demonstrated success gain, not proof that score differences are useful.\n\n## Evidence-based hypotheses\n\nThe original guard rejects near-constant predictions, and full terminal Q makes its relative floor depend on a large absolute continuation value. Z-score ignores absolute discriminability after passing the guard. Terminal TD-MPC2 actor continuation differs from Lattice+SAC. Distribution changes can be attenuated by final physical selection; their rates must be measured, not presumed. Candidate first actions may be duplicates even with different future parameters. Five-step labels and H1/common-Physical continuation labels must stay distinct.\n\n## Exp2/5 reuse and resources\n\nReuse exact reset/action-prefix replay, actual geometry, signed body distances, phase timings, private sampler snapshots, high float32 precision and cluster statistics. Existing formal Exp2/5 processes are not stopped or modified; overlapping resource usage is logged and latency cannot be labelled uncontended.\n\n## Pre-registered decision boundary\n\n20 new development maps, 30 validation maps, 100 held-out maps, original100 regression; split seed20261130. At least100 decision states, 60 real-labelled development states. Primary labels: first-action intervention plus common frozen Lattice+SAC+Physical continuation for20 steps; sequence labels: actual feedback with original sampled steering offsets for5 steps. Earliest risk origins spaced25 control steps, plus fixed ordinary25/75/125/175/225, without examining score disagreement or realized gains. No risk trigger is forced.\n\nPrimary ranking ties use actual return epsilon1e-4, score epsilon1e-6; map-cluster bootstrap5000. Eligible value requires >=10 represented maps, pair accuracy >=.55 with95% lower>.5, and an improved Top-1 regret against physical on development. Conservative Q is considered only if ensemble disagreement correlates with real ranking error. No validated value -> explicit scientific stop, lock P0, do not consume held-out maps to tune an unsupported hybrid. Safety screening permits no point increase in crash/OOR/mean cost; 3pp strict-success gain is a target, never a forced outcome.\n\nTraining range recorded by checkpoint: {json.dumps(train)}. New map ranges are7100000–7199999,7200000–7299999,7300000–7399999, excluding all observed local IDs. Unrecorded/deleted history cannot be proven absent; independence is scoped to the audited registry.\n'''
    (out/'INITIAL_AUDIT.md').write_text(text);(ROOT/'Experiments/exp3/INITIAL_AUDIT.md').write_text(text)
    return manifest
