"""Physical-score-near information and same-reference execution experiments."""
from pathlib import Path
import argparse,datetime,fcntl,json,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
import evaluate_model_suite
import numpy as np
import torch
from Experiments.common.io import save_json,sha,read_steps,atomic_csv,state
from Experiments.common.model_factory import configure_inference
from Experiments.common.telemetry import Recorder
from Experiments.exp3.diagnosis.analyze import datasets
from Experiments.exp3.evaluation.engine import Runner,save_rows,window_metrics
from Experiments.exp3.evaluation.collect import audit_origin,label_origin
from Experiments.exp3.evaluation.paired import paired_origin

METHODS={'P0':dict(weight=0.,kappa=0.,eta=0.,fusion='original',final_value=False),
         'P1':dict(weight=.5,kappa=1.,eta=0.,fusion='original',final_value=False),
         'P2':dict(weight=.5,kappa=0.,eta=0.,fusion='original',final_value=False)}


def fingerprints():
    files=list((ROOT/'Experiments/exp3').rglob('*.py'))
    for folder in ['planning','wm_elite_mppi','residual_rl','lattice','env','Experiments/common']:
        files+=list((ROOT/folder).glob('*.py'))
    files+=[ROOT/'agent.py',ROOT/'profiles/selected.yaml',ROOT/'Experiments/exp3/config.yaml']
    return {str(f.relative_to(ROOT)):sha(f) for f in files}


def prepare(out,source):
    path=out/'protocol.json'
    if path.exists():
        protocol=json.loads(path.read_text())
        if protocol['collector_sha256']!=fingerprints():raise RuntimeError('Follow-up executable changed; preserve this run and use a new output directory')
        if protocol['checkpoint_sha256']!=sha(ROOT/'models/wm200k_rl300k.pt'):raise RuntimeError('Frozen weight mismatch')
        return protocol
    old=json.loads((source/'manifest.json').read_text());gaps=[]
    # Calibration uses only development physical scores, never actual labels.
    # datasets loads the already-fixed origin index; outcomes are not consulted.
    for _,data,_ in datasets(source,'development'):
        scores=data['i0_physical_scores'];beta=float(data['physical_beta'])
        gaps.extend(abs(beta*(scores[i]-scores[j])) for i in range(8) for j in range(i+1,8))
    thresholds={str(q):float(np.quantile(gaps,q)) for q in [.1,.25,.5]}
    scenes=json.loads((ROOT/'Experiments/exp3/splits/validation.json').read_text())['scenarios']
    if any((source/'sources/validation'/str(s)/'episode.json').exists() for s in scenes):
        raise RuntimeError('Reserved validation cohort was already consumed; cannot label it new confirmation')
    protocol=dict(name='exp3_mechanism_followup_v1',registered_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        historical_source=str(source),checkpoint_sha256=old['checkpoint_sha256'],profile_sha256=old['profile_sha256'],
        collector_sha256=fingerprints(),seed=20261127,bootstrap_seed=20261201,bootstrap_samples=5000,
        permutation_samples=20000,return_tie_epsilon=1e-4,score_tie_epsilon=1e-6,
        near_physical_logit_gap=thresholds['0.25'],near_sensitivity_thresholds=thresholds,
        calibration='25th percentile of absolute pairwise physical-logit gaps, development only, no outcome labels',
        confirmation_scenes=scenes,scene_source='Previously reserved/unconsumed validation30; not the old test100',
        capture_rule='First native Physical risk trigger at step>=25; retain unavailable maps, no replacements',
        target_origins=30,minimum_confirmation_maps=20,windows=[5,10,20],primary_fixed_window=10,
        primary_execution_metrics=['lateral_error_rms','lateral_jerk_rms','mean_geometry_risk','discounted_return'],
        primary_contrasts=[['P0','Tracker'],['P1','P0'],['P2','P0']],
        multiplicity='Holm across all12 execution contrasts/metrics; near-pair Reward accuracy is one separate primary information test',
        layer1_primary='Within physical-score-near first Top8 pairs: Reward-only predicts actual5-step feedback return ordering',
        wm_score_variants=['reward','reward_q'],primary_reward_variant='reward',
        risk_component_match_atol=1e-8,
        resolved_pair_rule='abs(WM difference)>=max(.01,.001*mean(abs(WM scores))); descriptive subgroup, original guards unchanged',
        candidate_pool='Original first-iteration physical Top8; no oracle selection or new candidate generation',
        extra_metrics='heading, steering rate, acceleration, signed body/road/actor clearance, cost, progress, native events, latency',
        controls=METHODS,public_policy_unchanged=True,no_training=True,
        inference='Old cohorts are retrospective exploratory; only reserved30 are prospective confirmation. All metrics/outcomes reported.',
        timing='Shared workstation with existing Exp2/5; offline replay/label work excluded from online timer')
    save_json(path,protocol)
    save_json(out/'resource_overlap.json',dict(processes=subprocess.check_output(['ps','-eo','pid,etime,args'],text=True),not_interrupted=True))
    (out/'PROTOCOL.md').write_text('# Preregistered mechanism follow-up\n\n'+json.dumps(protocol,indent=2)+'\n\n'
        'Primary information target is matched5-step feedback return, not H1 or full-task success. '
        'Near physical score does not imply equal true safety. Per-pair road/obstacle/native components are retained. '
        'Layer2 freezes the SAME upstream reference and compares Tracker, Physical, originalWM+Q and reward-onlyWM. '
        'Native failures remain. Tracking/comfort/risk use common valid windows; actual fixed-window returns include terminal rewards. '
        'Positive and negative effects, unchanged actions, unavailable maps and all prespecified metrics remain visible. '
        'No tuning or deployment decision is made from this confirmation cohort.\n')
    return protocol


def capture(runner,scene,directory,*,reward_only=False):
    marker=directory/'capture.json'
    if marker.exists():return json.loads(marker.read_text())
    directory.mkdir(parents=True,exist_ok=True);obs=runner.reset(scene);actions=[];rewards=[];rows=[];runner.recorder=Recorder()
    step=0
    while True:
        step+=1
        origin=runner.capture(obs,actions,rewards,step) if step>=25 else None
        command,latency=runner.act(obs,t0=step==1)
        if origin is not None and runner.agent.last_plan.metrics['mppi/native_search_active']:
            origin['native_pre_progress']=rows[-1]['route_completion']
            location=directory/'origins'/f'{step:04d}';audit_origin(runner,origin,location,reward_only=reward_only)
            save_rows(directory/'prefix_steps.jsonl.gz',rows)
            item=dict(scene=scene,step=step,available=True,path=str(location.relative_to(runner.out)),
                selection='first native risk after25, without inspecting WM or outcomes',prefix_steps=len(rows))
            save_json(marker,item);print('CAPTURE',scene,step,flush=True);return item
        obs,row,done=runner.step_row(obs,command,step=step,planning_ms=latency,tag='source_Physical')
        rows.append(row);actions.append(command);rewards.append(row['environment_reward'])
        if done:
            save_rows(directory/'prefix_steps.jsonl.gz',rows)
            item=dict(scene=scene,available=False,reason='native episode terminated without eligible risk origin',end_reason=row['end_reason'])
            save_json(marker,item);return item


def tracker_branch(runner,origin,output):
    obs,_=runner.restore(origin);runner.recorder=Recorder();fixed=origin['reference_object'];rows=[]
    count=20 if fixed.horizon>=2.5 else 10
    for step in range(1,count+1):
        vehicle=runner.env.unwrapped_metadrive.agent;pre=state(vehicle);started=time.perf_counter()
        command=np.asarray(runner.agent.planner.structured.controller._track_path(vehicle,fixed)[0],np.float32)
        elapsed=1000*(time.perf_counter()-started)
        obs,reward,done,info=runner.env.step(command)
        if abs(float(reward)-float(info['tdmpc2_reward']))>1e-6:raise RuntimeError('Tracker reward definition mismatch')
        row=runner.recorder.row(runner.env,pre,None,command,command,info,reward,done,runner.geometry,
            scene=origin['scene'],method='A_lattice_sac',step=step,
            perturbation=dict(kind='nominal',severity=0.,nominal_action=command.tolist()),planning_ms=elapsed,
            reference=origin['reference'],fixed=True,metrics={})
        if not row['action_mapping_verified']:raise RuntimeError('Tracker executed-action mapping mismatch')
        row.update(method='Tracker',experiment='same_frozen_upstream_reference',origin_step=origin['step'],frozen_reference=True)
        rows.append(row)
        if done:break
    raw=output/'Tracker.jsonl.gz';save_rows(raw,rows)
    return dict(method='Tracker',scenario=origin['scene'],origin_step=origin['step'],first_action=rows[0]['applied_action'],
        raw_path=str(raw.relative_to(runner.out)),metrics=window_metrics(rows,windows=(5,10,20) if count==20 else (5,10),gamma=runner.gamma),
        initial_state_verified=True,reused_from_method=None)


def collect(out,protocol):
    runner=Runner(out,protocol['confirmation_scenes'],METHODS['P0'])
    try:
        for index,scene in enumerate(protocol['confirmation_scenes'],1):
            done=out/'completed'/f'{scene}.json'
            if done.exists():print('SKIP CONFIRMATION',scene,flush=True);continue
            save_json(out/'status.json',dict(status='running',stage='confirmation',scene=scene,index=index,total=30))
            entry=capture(runner,scene,out/'sources/confirmation'/str(scene))
            if not entry['available']:save_json(done,entry);continue
            origin_path=out/entry['path'];origin=torch.load(origin_path/'origin_state.pt',map_location='cpu',weights_only=False)
            runner.replay_with_policy(origin)
            save_json(origin_path/'independent_policy_replay.json',dict(full_policy_prefix_action_rng_history_verified=True))
            label_origin(runner,origin_path,out/'labels/confirmation'/str(scene)/f"{entry['step']:04d}",protocol)
            output=out/'paired/confirmation'/str(scene)/f"{entry['step']:04d}"
            paired_origin(runner,origin_path,output,protocol,METHODS,mode='fixed')
            file=output/'results.json';pair=json.loads(file.read_text())
            if not any(b['method']=='Tracker' for b in pair['branches']):
                pair['branches'].append(tracker_branch(runner,origin,output))
                pair['upstream_reference_hash']=origin['reference_hash'];pair['same_upstream_reference_all_methods']=True
                save_json(file,pair)
            save_json(done,dict(entry,actual_labels_complete=True,same_reference_four_methods_complete=True))
            print('CONFIRMATION COMPLETE',index,'/30',scene,flush=True)
    finally:runner.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['all','prepare','analyze','collect'],default='all')
    parser.add_argument('--source',type=Path,default=ROOT/'logs/exp3/cross_space_20261130')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'logs/exp3/mechanism_followup_20261201')
    args=parser.parse_args();out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=True);configure_inference()
    lock=(out/'.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    protocol=prepare(out,args.source.resolve())
    if args.stage=='prepare':print('Protocol registered BEFORE confirmation outcomes:',out/'PROTOCOL.md');return
    try:
        if args.stage in ['all','collect']:collect(out,protocol)
        from Experiments.exp3.mechanism_followup.analysis import analyze_all
        analyze_all(out,protocol)
        status='complete' if len(list((out/'completed').glob('*.json')))==30 else 'partial_analysis'
        save_json(out/'status.json',dict(status=status,completed_maps=len(list((out/'completed').glob('*.json')))))
        print('REPORT',out/'REPORT.md',flush=True)
    except Exception as error:
        save_json(out/'status.json',dict(status='incomplete',error=repr(error),completed_data_preserved=True));raise


if __name__=='__main__':main()
