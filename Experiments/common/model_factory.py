"""Reuse the retained checkpoint/configuration and opt-in tested WM elite class."""
import json
from pathlib import Path
import torch
from omegaconf import OmegaConf
import evaluate_model_suite as suite
from wm_elite_mppi.local_mppi import WMEliteMPPI
from Experiments.common.io import METHODS,RETAINED_HYBRID,ROOT,sha,save_json

def configure_inference():
    # The original WM elite entry point sets this in its sole process.
    # Fresh subprocesses do NOT inherit Torch's process-local setting.
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')

def raw_config(output,scenes):
    release=json.loads((ROOT/'models/manifest.json').read_text());checkpoint=ROOT/release['checkpoint']
    if sha(checkpoint)!=release['checkpoint_sha256']:raise RuntimeError('Frozen checkpoint SHA mismatch')
    raw=OmegaConf.load(ROOT/release['profile']);raw.checkpoint=str(checkpoint)
    raw.work_dir=str(output);raw.seed=20261127
    raw.enable_wandb=raw.save_agent=raw.save_video=False
    raw.benchmark.output_dir=str(output);raw.benchmark.collision_as_failure=True
    raw.metadrive.simulator.start_seed=min(scenes)
    raw.metadrive.simulator.num_scenarios=max(scenes)-min(scenes)+1
    effective,cfg=suite._make_cfg(raw,release['version'],checkpoint,scenes)
    # _make_cfg changes only counts; restore the full protocol seed range.
    cfg.metadrive['simulator'].update(start_seed=min(scenes),num_scenarios=max(scenes)-min(scenes)+1)
    return release,checkpoint,effective,cfg

def attach_wm_elite(p):
    old=p.local_mppi
    wm=OmegaConf.to_container(OmegaConf.load(ROOT/'wm_elite_mppi/config.yaml').wm_elite,resolve=True)
    wm.update(weight=.5,include_terminal_q=True)
    p.local_mppi=WMEliteMPPI(old.evaluator,p.mppi_cfg,horizon=old.horizon,action_dim=old.action_dim,device=old.device,wm_cfg=wm)

def retained_hybrid_options():
    return OmegaConf.to_container(OmegaConf.load(ROOT/'profiles/retained_mppi.yaml').hybrid,resolve=True)

def attach_mppi(planner,method):
    if method==RETAINED_HYBRID:
        from Experiments.exp3.scoring.local_mppi import clone_for
        planner.local_mppi=clone_for(planner,retained_hybrid_options())
    elif method==METHODS[1]:
        attach_wm_elite(planner)
    else:
        raise ValueError(f'Unknown MPPI method: {method}')

def make_agent(cfg,env,method,checkpoint):
    agent=suite._make_agent(cfg,env);state=agent.load(checkpoint)
    stack='world_model_residual_rl' if method=='A_lattice_sac' else 'full_mpr_mpc'
    suite._apply_evaluation_stack(agent.planner,stack,state)
    agent.set_global_step(max(agent.global_env_step,agent.planner.mppi_start_step))
    if method!=METHODS[0]:
        p=agent.planner;attach_mppi(p,method)
        if method==METHODS[1]:
            assert p.local_mppi.wm_weight==.5 and p.local_mppi.include_terminal_q
        # Coordinator reuses planning_time_ms for FULL planning time. Preserve
        # the actual local MPPI interval before that diagnostics-only overwrite.
        native_plan=p.local_mppi.plan
        def timed_local(*args,**kwargs):
            result=native_plan(*args,**kwargs)
            result.metrics['local_planning_time_ms']=result.metrics['planning_time_ms']
            return result
        p.local_mppi.plan=timed_local
    agent.eval()
    for parameter in agent.tdmpc_agent.model.parameters():parameter.requires_grad_(False)
    p=agent.planner
    if (p.local_mppi.num_samples,p.local_mppi.num_elites,p.local_mppi.iterations,p.tracking_evaluator.horizon)!=(64,8,4,5):
        raise RuntimeError('Frozen MPPI budget changed')
    if p.residual_state_dim!=535 or tuple(cfg.obs_shape['state'])!=(259,):raise RuntimeError('Frozen input dimensions changed')
    if p.tracking_evaluator.cfg['optimize_throttle'] or p.tracking_evaluator.cfg['steering_delta_bound']!=.08:
        raise RuntimeError('Frozen steering-only action bounds changed')
    sim=cfg.metadrive['simulator']
    if abs(float(sim.get('physics_world_step_size',.02))*int(sim['decision_repeat'])-.1)>1e-9:raise RuntimeError('Control period changed')
    print('EFFECTIVE MODEL',method,'stack=',stack,'sha256=',sha(checkpoint),flush=True)
    facts=dict(method=method,stack=stack,checkpoint_sha256=sha(checkpoint),
        mppi_enabled=method!=METHODS[0],samples=p.local_mppi.num_samples,elites=p.local_mppi.num_elites,
        iterations=p.local_mppi.iterations,physical_horizon=p.tracking_evaluator.horizon,
        steering_bound=p.tracking_evaluator.cfg['steering_delta_bound'],feedback=p.tracking_evaluator.cfg['feedback_rollout'],
        optimize_throttle=p.tracking_evaluator.cfg['optimize_throttle'],noise_rho=p.local_mppi.noise_rho.tolist(),
        wm_weight=getattr(p.local_mppi,'wm_weight',None),terminal_q=getattr(p.local_mppi,'include_terminal_q',None),
        float32_matmul_precision=torch.get_float32_matmul_precision(),torch_threads=torch.get_num_threads())
    if method==RETAINED_HYBRID:
        facts['joint_objective']=p.local_mppi.joint
    save_json(Path(cfg.work_dir)/'effective_configs'/f'{method}_runtime.json',facts)
    print('MPPI',json.dumps(facts),flush=True)
    return agent
