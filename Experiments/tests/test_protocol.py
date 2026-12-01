from pathlib import Path
import math,random
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from shapely.geometry import box,Point
from Experiments.exp5_robustness.perturbation_wrapper import ControlPerturbationWrapper
from Experiments.common.geometry_metrics import corners,signed_body_distance,project_local,reference_pose,wrap,SceneGeometry
from Experiments.common.statistics import mcnemar,holm,bootstrap_difference
from Experiments.common.io import ROOT

def perturb(kind,severity,repeat=1):
    return ControlPerturbationWrapper(kind,severity,scenario_seed=2054521,test_seed=20261127,noise_repeat_seed=repeat)

@pytest.mark.parametrize('kind',['nominal','gain','noise','delay'])
def test_zero_preserves_exact_command_and_all_global_rngs(kind):
    np.random.seed(4);torch.manual_seed(4);random.seed(4)
    n=np.random.get_state();t=torch.get_rng_state().clone();p=random.getstate()
    u=np.array([.28123456,-.472345],np.float32);w=perturb(kind,0)
    result,meta=w.apply(u)
    assert np.array_equal(result,u) and meta['standard_normal_sample'] is None
    assert np.array_equal(n[1],np.random.get_state()[1]) and n[2:]==np.random.get_state()[2:]
    assert torch.equal(t,torch.get_rng_state()) and p==random.getstate()

def test_gain_clipping_and_longitudinal_exact():
    u=np.array([.8,-.7],np.float32);actual,_=perturb('gain',.2).apply(u)
    assert np.isclose(actual[0],.64) and actual[1]==u[1]
    noisy=perturb('noise',2);result,meta=noisy.apply([1.,-.5])
    assert abs(result[0])<=1 and result[1]==-.5

def test_noise_matched_between_methods_levels_repeats_and_variance():
    a,b=perturb('noise',.02),perturb('noise',.05)
    x=np.array([a.apply([0.,.4])[0][0] for _ in range(10000)])
    y=np.array([b.apply([0.,.4])[0][0] for _ in range(10000)])
    assert np.allclose(x/.02,y/.05,atol=1e-6)
    assert abs(x.std()-.02)<.001 and abs(x.mean())<.001
    a.reset();c=perturb('noise',.02)
    assert [a.apply([0.,0.])[0][0] for _ in range(50)]==[c.apply([0.,0.])[0][0] for _ in range(50)]
    d=perturb('noise',.02,repeat=2)
    assert not np.isclose(c.apply([0.,0.])[0][0],d.apply([0.,0.])[0][0])

@pytest.mark.parametrize('delay',[1,2,3])
def test_fifo_delay_exact_neutral_initial_and_reset(delay):
    w=perturb('delay',delay);commands=[.1,.2,.3,.4,.5]
    result=[w.apply([x,.7])[0] for x in commands]
    assert np.allclose([u[0] for u in result],([0.]*delay+commands)[:len(commands)])
    assert all(u[1]==np.float32(.7) for u in result)
    w.reset();assert w.apply([.9,.7])[0][0]==0

def test_actual_obb_distance_separation_contact_penetration_rotation():
    a=corners([0.,0.,0.],4,2)
    assert np.isclose(signed_body_distance(a,corners([6.,0.,0.],4,2)),2.)
    assert np.isclose(signed_body_distance(a,corners([4.,0.,0.],4,2)),0.)
    assert np.isclose(signed_body_distance(a,corners([3.,0.,0.],4,2)),-1.)
    assert signed_body_distance(a,corners([0.,0.,np.pi/4],4,2))<0

def test_continuous_signed_projection_and_local_self_crossing():
    xy=np.array([[0.,0.],[10.,0.]])
    result=project_local([3.,2.],xy,previous_s=3,window=2)
    assert np.isclose(result['lateral'],2.) and np.isclose(result['arc'],3.)
    assert result['point']==[3.,0.] # not nearest discrete vertex
    loop=np.array([[-5.,-5.],[5.,5.],[-5.,5.],[5.,-5.]])
    p=project_local([.1,-.1],loop,previous_s=7.,window=2.)
    assert p['segment']==0 # the crossing second branch cannot steal projection
    assert np.isclose(float(wrap(-np.pi+.01-(np.pi-.01))),.02)

def test_reference_and_post_state_time_alignment():
    ref=dict(xy=[[0,0],[1,0],[2,0]],t=[0,.1,.2],horizon=.2)
    assert reference_pose(ref,.1)==[1.,0.,0.]
    assert reference_pose(ref,.05)==[.5,0.,0.]
    with pytest.raises(ValueError):reference_pose(ref,.3)

def test_road_and_cone_real_body_geometry_not_center_distance():
    scene=SceneGeometry.__new__(SceneGeometry);scene.road=box(-20,-2,20,2);scene.boundary=scene.road.boundary
    measured=scene.measure([0,0,0],4,2,[])
    assert measured['road_clearance']==1 and measured['obstacle_clearance'] is None
    invaded=scene.measure([0,1.5,0],4,2,[])
    assert np.isclose(invaded['road_clearance'],-.5) and invaded['unsafe']
    circle=dict(kind='obstacle',shape='circle',radius=.5,x=3.,y=0.,length=.5,width=.5,heading=0.)
    assert np.isclose(scene.measure([0,0,0],4,2,[circle])['obstacle_clearance'],.5)

def test_map_cluster_bootstrap_and_exact_binary_test():
    rows=[dict(scenario=1,delta=1.),dict(scenario=1,delta=1.),dict(scenario=2,delta=-1.)]
    result=bootstrap_difference(rows,['delta'],2000,7)
    assert np.isclose(result['delta'],1/3)
    r=mcnemar([False,False,True,True],[True,True,True,False])
    assert r['rescued']==2 and r['induced']==1 and r['both_success']==1
    assert holm([.01,.04,.03])==pytest.approx([.03,.06,.06])

def test_locked_paper_mppi_is_full_q_not_reward_only():
    from omegaconf import OmegaConf
    cfg=OmegaConf.load(ROOT/'Experiments/config.yaml')
    ours=cfg.methods.B_mpr_mpc_lambda0p5_q
    assert ours.wm_weight==.5 and ours.include_terminal_q and ours.stack=='full_mpr_mpc'
    assert list(cfg.perturbations.gain)==[0,.05,.10,.20]

def test_measured_acceleration_jerk_units_and_disabled_mppi_nulls():
    from Experiments.common.telemetry import Recorder
    from Experiments.common.io import state
    v=SimpleNamespace(position=np.array([0.,0.]),velocity=np.array([0.,0.]),heading_theta=0.,
        LENGTH=4.,WIDTH=2.,current_action=np.array([0.,.2]),navigation=SimpleNamespace(checkpoints=['a','b']),lane=object())
    env=SimpleNamespace(unwrapped_metadrive=SimpleNamespace(agent=v))
    measured=dict(obstacle_clearance=None,vehicle_clearance=None,road_clearance=1.,body_clearance=1.,geometry_risk=.1,unsafe=False)
    geometry=SimpleNamespace(actors=lambda:[],measure=lambda *args:measured)
    reference=dict(xy=[[0.,0.],[10.,0.]],t=[0.,1.],horizon=1.)
    recorder=Recorder(.1);rows=[]
    for i in [1,2]:
        pre=state(v);v.velocity=np.array([float(i),0.]);v.position=np.array([i*.1,0.])
        row=recorder.row(env,pre,None,[0.,.2],[0.,.2],{},0.,False,geometry,scene=1,method='A_lattice_sac',step=i,
            perturbation=dict(nominal_action=[0.,.2]),planning_ms=1.,reference=reference,fixed=True,metrics={})
        rows.append(row)
    assert rows[0]['longitudinal_acceleration']==pytest.approx(10.)
    assert rows[0]['longitudinal_jerk'] is None and rows[1]['longitudinal_jerk']==pytest.approx(0.)
    assert rows[0]['post_time']==.1 and rows[0]['reference_time']==.1
    assert rows[0]['lateral_acceleration']==0 and rows[0]['lateral_jerk'] is None
    assert all(value is None for value in rows[0]['mppi'].values())

def test_fixed_reference_statistics_keeps_origin_pairs_inside_maps(tmp_path):
    import json
    from Experiments.common.io import METHODS,atomic_csv
    from Experiments.common.statistics import fixed_reference_statistics
    rows=[]
    for scene,origin,delta in [(1,50,2.),(1,150,2.),(2,50,-2.)]:
        for method,value in zip(METHODS,[5.,5.+delta]):
            rows.append(dict(method=method,scenario=scene,origin_step=origin,window_steps=5,
                common_lateral_error_rms=value))
    atomic_csv(tmp_path/'exp2/fixed_reference_metrics.csv',rows)
    fixed_reference_statistics(tmp_path,2000,7)
    report=json.loads((tmp_path/'exp2/fixed_reference_statistics.json').read_text())[0]
    assert report['paired_origins']==3 and report['unique_maps']==2
    assert report['common_lateral_error_rms']==pytest.approx(0.) # map equal, not 3 origins as 3 maps

def test_parallel_runtime_json_writers_do_not_share_temporary_files(tmp_path):
    import json
    from concurrent.futures import ThreadPoolExecutor
    from Experiments.common.io import save_json
    path=tmp_path/'nested/runtime.json'
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda i:save_json(path,dict(writer=i,payload=list(range(20)))),range(40)))
    data=json.loads(path.read_text())
    assert data['writer'] in range(40) and data['payload']==list(range(20))
    assert not list(path.parent.glob('*.tmp'))

def test_worker_precision_matches_original_wm_elite_entrypoint():
    from Experiments.common.model_factory import configure_inference
    old=torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision('highest');configure_inference()
        assert torch.get_float32_matmul_precision()=='high'
        assert torch.get_num_threads()==1
    finally:torch.set_float32_matmul_precision(old)
