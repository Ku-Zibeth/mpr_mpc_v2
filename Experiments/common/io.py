from pathlib import Path
import gzip,hashlib,json,os,tempfile
import numpy as np
import torch
from evaluation_pairing import clean,digest
from tools.run_native_ablation100 import atomic_csv as _atomic_csv

ROOT=Path(__file__).resolve().parents[2]
METHODS=('A_lattice_sac','B_mpr_mpc_lambda0p5_q')
RETAINED_HYBRID='B_mpr_mpc_retained_hybrid'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def read_steps(path):
    with gzip.open(path,'rt') as f:return [json.loads(line) for line in f]

def save_json(path,data):
    # Several conditions of the same method can publish identical runtime
    # facts concurrently. A shared '.tmp' name races at os.replace().
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(mode='w',dir=path.parent,prefix=path.name+'.',suffix='.tmp',delete=False) as stream:
            temporary=Path(stream.name)
            json.dump(clean(data),stream,indent=2,allow_nan=False);stream.flush();os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None and temporary.exists():temporary.unlink()

def atomic_csv(path,rows):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    return _atomic_csv(path,rows)

def state(vehicle):
    velocity=np.asarray(vehicle.velocity,dtype=float)[:2]
    return dict(x=float(vehicle.position[0]),y=float(vehicle.position[1]),heading=float(vehicle.heading_theta),
        speed_mps=float(np.linalg.norm(velocity)),velocity_x=float(velocity[0]),velocity_y=float(velocity[1]),
        length=float(vehicle.LENGTH),width=float(vehicle.WIDTH),
        previous_action=clean(np.asarray(vehicle.current_action,dtype=float)))

def policy_history(agent):
    p=agent.planner
    # The encoder/SAC are feed-forward. Hash the remaining actual-action and
    # private sampler history, not copies of model tensors or fake snapshots.
    return dict(generator=digest(p.local_mppi.generator.get_state()),
        tdmpc_previous_mean=digest(agent.tdmpc_agent._prev_mean),
        episode_seed=getattr(p,'_episode_seed',None),
        controller_type=type(p.structured.controller).__name__)

def path_record(path):
    result=dict(xy=clean(path.xy),target_d=float(path.target_d),target_speed=float(path.target_speed),horizon=float(path.horizon))
    for key in ('t','s','s_d','d','d_d','yaw'):
        value=getattr(path,key,None)
        if value is not None:result[key]=clean(value)
    return result
