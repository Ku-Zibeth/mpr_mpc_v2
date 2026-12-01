"""Audited, resumable real-environment Experiment 3. No training/default edits."""
from pathlib import Path
import argparse,concurrent.futures,fcntl,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import evaluate_model_suite
from Experiments.common.model_factory import configure_inference
from Experiments.common.io import save_json,sha
from Experiments.exp3.audit.prepare import prepare,code_hashes


def load(path):return json.loads(path.read_text())


def plan_origins(out,manifest,split,count):
    destination=out/'plans'/f'{split}_origins.json'
    if destination.exists():return load(destination)['origins']
    maps=manifest['splits'][split];candidates={};all_states=0
    for scene in maps:
        path=out/'sources'/split/str(scene)/'episode.json'
        if not path.exists():raise RuntimeError('Source cohort is incomplete')
        items=load(path)['origins'];all_states+=len(items)
        candidates[scene]=sorted([r for r in items if r['risk']],key=lambda r:r['step'])
    chosen=[]
    for index in range(20):
        for scene in maps:
            if len(candidates[scene])>index:chosen.append(candidates[scene][index])
            if len(chosen)==count:break
        if len(chosen)==count:break
    report=dict(origins=chosen,requested=count,available_risk_states=sum(map(len,candidates.values())),
        decision_states=all_states,unique_maps=len({r['scene'] for r in chosen}),
        rule='Round-robin scene order; earliest risk states spaced>=25; selection never inspects WM disagreement or realized gains')
    save_json(destination,report)
    if len(chosen)<count or (split=='development' and all_states<manifest['protocol']['minimum_decision_states']) or (split=='test' and report['unique_maps']<30):
        save_json(out/'COVERAGE_FAILURE.json',dict(split=split,**report))
        raise RuntimeError('Pre-registered real-state coverage not met; no scene substitution permitted')
    return chosen


def worker(out,payload,manifest):
    from Experiments.exp3.evaluation.engine import Runner
    from Experiments.exp3.evaluation.collect import full_episode,label_origin
    from Experiments.exp3.evaluation.paired import paired_origin
    kind=payload['kind'];split=payload['split'];protocol=manifest['protocol'];p0=protocol['methods']['P0']
    r=Runner(out,manifest['splits'][split],payload.get('options',p0))
    try:
        if kind in ('source','closed'):
            for scene in payload['items']:
                path=out/'sources'/split/str(scene) if kind=='source' else out/'closed'/split/payload['method']/str(scene)
                full_episode(r,scene,path,protocol,collect_origins=kind=='source',technical_steps=0)
        else:
            for i,entry in enumerate(payload['items']):
                directory=out/entry['path']
                if i==0:
                    import torch
                    origin=torch.load(directory/'origin_state.pt',map_location='cpu',weights_only=False)
                    r.replay_with_policy(origin)
                    save_json(out/'replay_verification'/f'{os.getpid()}.json',dict(scene=origin['scene'],step=origin['step'],
                        full_policy_replay_and_captured_history_replay_agree=True,observation_vehicle_traffic_rng_reference_verified=True))
                if kind=='labels':label_origin(r,directory,out/'labels'/split/str(entry['scene'])/f"{entry['step']:04d}",protocol)
                else:paired_origin(r,directory,out/'exp3b_realized_value'/kind/str(entry['scene'])/f"{entry['step']:04d}",protocol,payload['methods'],mode=kind)
    finally:r.close()


class Stages:
    def __init__(self,args,out,manifest):self.args=args;self.out=out;self.m=manifest;self.counter=0
    def dispatch(self,kind,split,items,**extra):
        chunks=[items[i::self.args.jobs] for i in range(self.args.jobs)];tasks=[]
        save_json(self.out/'status.json',dict(status='running',stage=kind,split=split,items=len(items),jobs=self.args.jobs))
        for index,chunk in enumerate(chunks):
            if not chunk:continue
            self.counter+=1;label=f'{self.counter:03d}_{kind}_{split}_{index}_{extra.get("method","")}'
            path=self.out/'tasks'/f'{label}.json';save_json(path,dict(kind=kind,split=split,items=chunk,**extra));tasks.append((path,label))
        def execute(task):
            path,label=task;cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'--output-dir',str(self.out),'--worker',str(path)]
            with (self.out/'tasks'/f'{label}.log').open('a') as log:
                process=subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
                save_json(self.out/'tasks'/f'{label}.pid.json',dict(pid=process.pid,kind=kind,split=split))
                for line in process.stdout:log.write(line);log.flush();print(f'[{label}] {line.rstrip()}',flush=True)
                code=process.wait()
            if code:raise RuntimeError(f'Actual experiment worker failed ({code}): {self.out/"tasks"/(label+".log")}')
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.args.jobs) as pool:
            for future in concurrent.futures.as_completed([pool.submit(execute,t) for t in tasks]):future.result()

    def source(self,split):
        pending=[s for s in self.m['splits'][split] if not (self.out/'sources'/split/str(s)/'episode.json').exists()]
        if pending:self.dispatch('source',split,pending)

    def labels(self,split):
        count=self.m['protocol'][f'{split}_label_states']
        origins=plan_origins(self.out,self.m,split,count)
        pending=[r for r in origins if not (self.out/'labels'/split/str(r['scene'])/f"{r['step']:04d}"/'labels.json').exists()]
        if pending:self.dispatch('labels',split,pending)
        return origins

    def diagnosis(self):
        self.source('development');self.labels('development')
        from Experiments.exp3.diagnosis.analyze import analyze
        analyze(self.out,self.m)

    def closed(self,split,methods):
        for name,options in methods.items():
            if name=='P0':continue # exact source episodes are the Physical control
            pending=[s for s in self.m['splits'][split] if not (self.out/'closed'/split/name/str(s)/'episode.json').exists()]
            if pending:self.dispatch('closed',split,pending,method=name,options=options)

    def selection(self):
        lock=self.out/'phase2_selection/selected_hybrid.json'
        if lock.exists():return load(lock)['options']
        if len(list((self.out/'labels/development').glob('*/*/labels.json')))<self.m['protocol']['development_label_states']:
            self.diagnosis()
        from Experiments.exp3.diagnosis.analyze import select_development
        from Experiments.exp3.evaluation.summary import choose_validation
        physical,candidates=select_development(self.out,self.m)
        if not candidates:
            options=physical;reason='No development value passed the frozen real-ranking/regret gate; stop hybrid tuning, preserve P0. Held-out remains a fixed negative/mechanism comparison.'
        else:
            fixed={k:v for k,v in self.m['protocol']['methods'].items() if k!='P0'}
            self.closed('development',fixed|candidates)
            # Development failures are not replaced; all options and outcomes kept.
            from Experiments.exp3.evaluation.summary import screen_development
            survivors=screen_development(self.out,self.m,candidates)
            if survivors:
                self.source('validation');self.closed('validation',fixed|survivors)
                options,reason=choose_validation(self.out,self.m,survivors)
            else:options=dict(self.m['protocol']['methods']['P0'],id='P0',reliable=False);reason='All development closed-loop candidates failed fixed safety/return screens; no threshold changes.'
        record=dict(options=options,reason=reason,checkpoint_sha256=self.m['checkpoint_sha256'],
            profile_sha256=self.m['profile_sha256'],development_maps=self.m['splits']['development'],validation_maps=self.m['splits']['validation'],
            no_heldout_outcomes_seen_before_lock=True,selected_options_sha256=None)
        from evaluation_pairing import digest
        record['selected_options_sha256']=digest(options);save_json(lock,record)
        from omegaconf import OmegaConf
        target=ROOT/'Experiments/exp3/selected_hybrid.yaml'
        if target.exists() and OmegaConf.to_container(OmegaConf.load(target),resolve=True)!=record:raise RuntimeError('Refusing to overwrite an existing selected configuration')
        OmegaConf.save(OmegaConf.create(record),target)
        OmegaConf.save(OmegaConf.create(record),self.out/'phase2_selection/selected_hybrid.yaml')
        text='# Method selection\n\n'+reason+'\n\n'+json.dumps(record,indent=2)+'\n\nP0/P1/P2 fixed controls are retained. H3/H4 are not promoted without execution-error-derived physical admission tolerances. Final value remains opt-in and disabled in the selected method unless justified. No held-out tuning.\n'
        (ROOT/'Experiments/exp3/METHOD_SELECTION_REPORT.md').write_text(text);(self.out/'phase2_selection/METHOD_SELECTION_REPORT.md').write_text(text)
        return options

    def exp3a(self):
        self.source('test');self.labels('test')
        from Experiments.exp3.diagnosis.analyze import analyze
        analyze(self.out,self.m,'test')

    def exp3b(self,selected):
        self.source('test')
        origins=plan_origins(self.out,self.m,'test',self.m['protocol']['test_label_states'])
        methods=dict(P0=self.m['protocol']['methods']['P0'],P1=self.m['protocol']['methods']['P1'],Selected=selected)
        for kind in ['h1','fixed']:
            pending=[r for r in origins if not (self.out/'exp3b_realized_value'/kind/str(r['scene'])/f"{r['step']:04d}"/'results.json').exists()]
            if pending:self.dispatch(kind,'test',pending,methods=methods)
        full={'P1':methods['P1']}
        if selected.get('id','P0')!='P0':full['Selected']=selected
        self.closed('test',full)

    def regression(self,selected):
        # Reuse immutable historical controls only after full provenance checks.
        old=ROOT/'logs/benchmark/wm_elite_fixed100_20261126_000804';marker=old/'manifest.json'
        expected=load(marker) if marker.exists() else {}
        if expected.get('checkpoint_sha256')==self.m['checkpoint_sha256'] and expected.get('profile_sha256')==self.m['profile_sha256'] and expected.get('scenarios')==self.m['splits']['regression']:
            groups={'P0':'A_tracking_lambda0','P1':'C_full_return_lambda0p5'};records=[]
            for method,label in groups.items():
                for scene in self.m['splits']['regression']:
                    p=old/'completed'/label/f'{scene}.json'
                    if not p.exists():raise RuntimeError('Historical regression record missing; no invented rows')
                    obj=load(p);records.append(dict(method=method,scenario=scene,row=obj['row'],source_path=str(p),source_sha256=sha(p),reused=True))
            save_json(self.out/'regression/reused_controls.json',records)
        else:
            self.source('regression');self.closed('regression',{'P1':self.m['protocol']['methods']['P1']})
        if selected.get('id','P0')!='P0':self.closed('regression',{'Selected':selected})
        else:save_json(self.out/'regression/selected_alias.json',dict(method='Selected',identical_to='P0',reason='Exact algorithm identity; reuse is not an additional independent trial'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['all','audit','diagnosis','selection','exp3a','exp3b','regression','plot','statistics'],default='all')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'logs/exp3/cross_space_20261130')
    parser.add_argument('--resume',action='store_true');parser.add_argument('--jobs',type=int,choices=[1,2],default=2)
    parser.add_argument('--worker',type=Path,help=argparse.SUPPRESS)
    args=parser.parse_args();out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=True);configure_inference()
    if args.worker:
        manifest=load(out/'manifest.json')
        if manifest['code_sha256']!=code_hashes():raise RuntimeError('Exp3 executable code changed during collection')
        try:worker(out,load(args.worker),manifest)
        except Exception as error:
            save_json(out/'failures'/f'{args.worker.stem}.json',dict(error=repr(error),task=load(args.worker)))
            raise
        return
    if args.stage in ('plot','statistics'):
        from Experiments.exp3.evaluation.summary import summarize_all
        summarize_all(out,load(out/'manifest.json'))
        if args.stage=='plot':
            from Experiments.exp3.plotting.figures import plot_all
            plot_all(out,load(out/'manifest.json'))
        return
    lock=(out/'.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest=prepare(out,args.resume)
    if manifest.get('jobs',args.jobs)!=args.jobs:raise RuntimeError('Resource concurrency changed; use a new experiment')
    if 'jobs' not in manifest:manifest['jobs']=args.jobs;save_json(out/'manifest.json',manifest)
    runner=Stages(args,out,manifest)
    try:
        if args.stage=='audit':return
        if args.stage in ('all','diagnosis'):runner.diagnosis()
        if args.stage in ('all','selection'):selected=runner.selection()
        else:
            p=out/'phase2_selection/selected_hybrid.json';selected=load(p)['options'] if p.exists() else None
        if args.stage in ('exp3a','exp3b','regression') and selected is None:raise RuntimeError('Lock a development/validation configuration before consuming test maps')
        if args.stage in ('all','exp3a'):runner.exp3a()
        if args.stage in ('all','exp3b'):runner.exp3b(selected)
        if args.stage in ('all','regression'):runner.regression(selected)
        from Experiments.exp3.evaluation.summary import summarize_all
        from Experiments.exp3.plotting.figures import plot_all
        summarize_all(out,manifest);plot_all(out,manifest)
        save_json(out/'status.json',dict(status='complete',stage=args.stage))
    except Exception as error:
        save_json(out/'status.json',dict(status='incomplete',stage=args.stage,error=repr(error),completed_data_preserved=True))
        from Experiments.exp3.evaluation.summary import summarize_all
        summarize_all(out,manifest)
        raise


if __name__=='__main__':main()
