import copy,gzip,hashlib,json,os,pickle,random,tempfile,time
from pathlib import Path
import numpy as np
import torch
from common.seed import set_seed
from evaluation_pairing import snapshot,digest
from tools.run_native_ablation100 import make_paired_env
from Experiments.common.io import ROOT,save_json,state,policy_history,path_record,clean
from Experiments.common.model_factory import raw_config,configure_inference,suite
from Experiments.common.geometry_metrics import SceneGeometry
from Experiments.common.telemetry import Recorder,summarize
from Experiments.exp3.scoring.local_mppi import CoordinatedMPPI
from Experiments.exp3.scoring.value import DecomposedValue


def atomic_torch(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,suffix='.tmp',delete=False) as f:temp=Path(f.name)
    try:torch.save(value,temp);temp.replace(path)
    finally:
        if temp.exists():temp.unlink()


def rng_capture():
    return dict(python=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state())


def rng_restore(r):
    random.setstate(r['python']);np.random.set_state(r['numpy']);torch.set_rng_state(r['cpu']);torch.cuda.set_rng_state(r['cuda'])


def controller_state(agent):
    controller=agent.planner.structured.controller
    return dict(controller=copy.deepcopy({k:v for k,v in vars(controller).items() if k not in ['config','planner']}),
        planner=copy.deepcopy({k:v for k,v in vars(controller.planner).items() if k not in ['config','_lane_centerline_cache']}))


def state_hash(value):return hashlib.sha256(pickle.dumps(value,protocol=4)).hexdigest()


def install(agent,options):
    p=agent.planner;old=p.local_mppi
    p.local_mppi=CoordinatedMPPI(p.evaluator,p.mppi_cfg,horizon=old.horizon,action_dim=old.action_dim,device=old.device,options=options)
    return p.local_mppi


class Runner:
    def __init__(self,out,scenes,options):
        configure_inference();self.out=Path(out);self.scenes=list(scenes);self.options=dict(options)
        metadata=self.out/'workers'/str(os.getpid());metadata.mkdir(parents=True,exist_ok=True)
        release,checkpoint,effective,cfg=raw_config(metadata,scenes);self.cfg=cfg;set_seed(cfg.seed)
        directory=self.out/'initial_states';directory.mkdir(parents=True,exist_ok=True)
        references={int(p.stem):json.loads(p.read_text())['hashes'] for p in directory.glob('*.json')}
        self.observed={};self.env=make_paired_env(cfg,metadata,'exp3',references,self.observed,factory=suite.make_env)
        self.agent=suite._make_agent(cfg,self.env);checkpoint_state=self.agent.load(checkpoint)
        suite._apply_evaluation_stack(self.agent.planner,'full_mpr_mpc',checkpoint_state)
        self.agent.set_global_step(max(self.agent.global_env_step,self.agent.planner.mppi_start_step));self.agent.eval()
        for parameter in self.agent.tdmpc_agent.model.parameters():parameter.requires_grad_(False)
        self.mp=install(self.agent,options)
        p=self.agent.planner
        if (self.mp.num_samples,self.mp.num_elites,self.mp.iterations,p.tracking_evaluator.horizon,p.residual_state_dim)!=(64,8,4,5,535):raise RuntimeError('Frozen budget/input changed')
        self.gamma=float(self.agent.tdmpc_agent.discount)
        if abs(self.gamma-.995)>1e-7:raise RuntimeError('Frozen discount changed')
        from omegaconf import OmegaConf
        OmegaConf.save(effective,metadata/'effective_config.yaml')
        save_json(metadata/'effective_method.json',dict(options=options,gamma=self.gamma,precision=torch.get_float32_matmul_precision(),
            samples=64,elites=8,iterations=4,physical_horizon=5,steering_bound=p.tracking_evaluator.cfg['steering_delta_bound']))

    def reset(self,scene,options=None):
        self.scene=int(scene);seed=(self.cfg.seed+self.scene)%2**32
        self.mp=install(self.agent,self.options if options is None else options)
        self.agent.planner.reset(seed=seed);set_seed(seed);obs=self.env.reset(seed=self.scene)
        self.geometry=SceneGeometry(self.env)
        initial=snapshot(self.env,obs);initial['geometry_hash']=self.geometry.initial_fingerprint()
        path=self.out/'initial_states'/f'{scene}.json'
        if path.exists():
            old=json.loads(path.read_text())
            if old['hashes']!=initial['hashes'] or old['geometry_hash']!=initial['geometry_hash']:
                raise RuntimeError('Reset physical/RNG/observation/body geometry mismatch')
        else:save_json(path,initial)
        return obs

    def act(self,obs,t0=False):
        started=time.perf_counter()
        with torch.no_grad():action=self.agent.act(obs,t0=t0,eval_mode=True)
        action=action.detach().cpu().numpy().copy()
        return action,1000*(time.perf_counter()-started)

    def capture(self,obs,actions,rewards,step):
        control=controller_state(self.agent)
        return dict(scene=self.scene,step=step,snapshot=snapshot(self.env,obs),rng=rng_capture(),
            generator=self.mp.generator.get_state().clone(),td_previous_mean=self.agent.tdmpc_agent._prev_mean.detach().clone(),
            controller=control,controller_hash=state_hash(control),history=policy_history(self.agent),
            prefix_actions=np.asarray(actions,np.float32),prefix_rewards=np.asarray(rewards,float))

    def restore(self,origin):
        """Replay actual physics; restore serialized functional policy/RNG state.

        The policy is feed-forward; controller last fields and cache are real
        captured data, not synthetic future features. Exact hashes and a
        regenerated source action/reference must pass BEFORE any intervention.
        """
        obs=self.reset(origin['scene'])
        for action,expected_reward in zip(origin['prefix_actions'],origin['prefix_rewards']):
            obs,reward,done,info=self.env.step(action)
            if done or not np.isclose(float(reward),expected_reward,atol=1e-6,rtol=0):raise RuntimeError('Replay prefix reward/termination mismatch')
        physical=snapshot(self.env,obs)
        for key in ['observation','vehicle','traffic']:
            if physical['hashes'][key]!=origin['snapshot']['hashes'][key]:raise RuntimeError(f'Prefix target {key} mismatch')
        c=self.agent.planner.structured.controller
        for key,value in origin['controller']['controller'].items():setattr(c,key,copy.deepcopy(value))
        for key,value in origin['controller']['planner'].items():setattr(c.planner,key,copy.deepcopy(value))
        c.planner._lane_centerline_cache={} # map object IDs change after native destruction; rebuild pure geometry cache
        self.mp.generator.set_state(origin['generator']);self.agent.tdmpc_agent._prev_mean.copy_(origin['td_previous_mean'].to(self.agent.device))
        rng_restore(origin['rng'])
        actual=snapshot(self.env,obs)
        if actual['hashes']!=origin['snapshot']['hashes'] or policy_history(self.agent)!=origin['history']:
            raise RuntimeError('Functional policy/RNG restoration failed; refusing actual labels')
        # deepcopy/pickle can change array memo serialization: compare actual
        # functional values recursively through the canonical experiment hash.
        if digest(clean_controller(controller_state(self.agent)))!=digest(clean_controller(origin['controller'])):
            raise RuntimeError('Captured controller state mismatch')
        action,elapsed=self.act(obs,t0=False)
        if not np.array_equal(action,origin['source_action']):raise RuntimeError('Regenerated source action mismatch')
        if digest(path_record(self.agent.last_plan.refined_path))!=origin['reference_hash']:
            raise RuntimeError('Regenerated source reference mismatch')
        if not torch.equal(self.mp.generator.get_state(),origin['post_generator']):raise RuntimeError('Regenerated sampler history mismatch')
        return obs,action

    def replay_with_policy(self,origin):
        """Independent slow-path check of the captured-history fast replay."""
        obs=self.reset(origin['scene'])
        for i,(expected,reward_expected) in enumerate(zip(origin['prefix_actions'],origin['prefix_rewards'])):
            action,_=self.act(obs,t0=i==0)
            if not np.array_equal(action,expected):raise RuntimeError('Full-policy prefix action mismatch')
            obs,reward,done,info=self.env.step(action)
            if done or not np.isclose(float(reward),reward_expected,atol=1e-6,rtol=0):raise RuntimeError('Full-policy prefix label mismatch')
        if snapshot(self.env,obs)['hashes']!=origin['snapshot']['hashes']:raise RuntimeError('Full policy replay target mismatch')
        if policy_history(self.agent)!=origin['history']:raise RuntimeError('Full policy history mismatch')
        return self.restore(origin)

    def step_row(self,obs,command,*,step,planning_ms,reference=None,fixed=False,tag=''):
        pre=state(self.env.unwrapped_metadrive.agent);obs,reward,done,info=self.env.step(command)
        if abs(float(reward)-float(info['tdmpc2_reward']))>1e-6:raise RuntimeError('Reward definition mismatch')
        plan=self.agent.last_plan
        row=self.recorder.row(self.env,pre,plan,command,command,info,reward,done,self.geometry,scene=self.scene,
            method='B_mpr_mpc_lambda0p5_q',step=step,perturbation=dict(kind='nominal',severity=0.,noise_repeat_seed=1),
            planning_ms=planning_ms,reference=reference,fixed=fixed)
        row.update(exp3_method=tag,continuation='frozen Lattice+SAC+Physical MPPI',
            actual_tdmpc2_reward=float(info['tdmpc2_reward']))
        return obs,row,done

    def close(self):self.env.close()


def clean_controller(value):
    if isinstance(value,dict):return {str(k):clean_controller(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean_controller(v) for v in value]
    if hasattr(value,'__dict__'):return dict(type=type(value).__name__,fields=clean_controller(vars(value)))
    return clean(value)


def save_rows(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.partial.gz')
    with gzip.open(temp,'wt') as f:
        for row in rows:f.write(json.dumps(clean(row),allow_nan=False)+'\n')
    temp.replace(path)


def window_metrics(rows,windows=(5,10,20),gamma=.995):
    result=[]
    for window in windows:
        selected=rows[:window]
        if not selected:continue
        result.append(dict(window=window,valid_steps=len(selected),early_terminated=len(selected)<window,
            discounted_return=sum(gamma**i*r['environment_reward'] for i,r in enumerate(selected)),
            cost=sum(r['safety_cost'] for r in selected),crash=any(r['collision'] for r in selected),
            out_of_road=any(r['out_of_road'] for r in selected),route_progress=selected[-1]['route_completion']-selected[0]['route_completion'],
            **summarize(selected)))
    return result
