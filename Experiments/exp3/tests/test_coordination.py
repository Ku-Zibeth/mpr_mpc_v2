from dataclasses import replace
from unittest.mock import Mock
import numpy as np
import pytest
import torch
from planning.local_mppi import LocalMPPI
from wm_elite_mppi.local_mppi import WMEliteMPPI
from wm_elite_mppi.scoring import EliteWorldModelScorer
from wm_elite_mppi.tests.test_wm_elite import fake_source
from tests.test_tracking_mppi import evaluator
from tests.test_native_road import line
from Experiments.exp3.scoring.local_mppi import CoordinatedMPPI
from Experiments.exp3.scoring.value import DecomposedValue
from Experiments.exp3.scoring.fusion import calibrated_weights,final_admission
from Experiments.exp3.diagnosis.analyze import ranking


@pytest.mark.parametrize('seed',[1,17,20261127])
def test_lambda_zero_preserves_actions_raw_candidates_distribution_and_sampler(seed):
    e,c=evaluator();b=torch.zeros(11,2);b[:,0]=.05;b[:,1]=1
    cfg=dict(objective_mode='tracking',record_candidates=True)
    old=LocalMPPI(None,cfg,horizon=10,action_dim=2,device='cpu')
    new=CoordinatedMPPI(None,cfg,horizon=10,action_dim=2,device='cpu',options=dict(weight=0,kappa=0))
    new.scorer=Mock(side_effect=AssertionError('P0 must never query WM'));new.audit_enabled=True
    old.reset(seed);new.reset(seed)
    a=old.plan(torch.zeros(1,512),b,eval_mode=True,tracking_evaluator=e,tracking_context=c)
    r=new.plan(torch.zeros(1,512),b,eval_mode=True,tracking_evaluator=e,tracking_context=c)
    for key in ['action','selected_sequence','final_mean','final_std']:assert torch.equal(getattr(a,key),getattr(r,key))
    assert torch.equal(old.generator.get_state(),new.generator.get_state())
    for x,y in zip(a.candidate_trace['iterations'],r.candidate_trace['iterations']):assert torch.equal(x['actions'],y['actions']) and torch.equal(x['scores'],y['scores'])
    assert len(new.audit)==4 and new.audit[0]['parameters'].shape==(8,11,2)
    assert new.audit[0]['applied_actions'].shape==(8,5,2)
    assert not np.array_equal(new.audit[0]['parameters'][:,1:5,1],new.audit[0]['applied_actions'][:,1:5,1])


@pytest.mark.parametrize('terminated',[False,True])
@pytest.mark.parametrize('kappa',[0.,1.])
def test_decoded_rewards_discount_masks_and_terminal_policy_match_original(terminated,kappa):
    source=fake_source(terminated);z=torch.zeros(1,2);a=torch.zeros(8,5,2)
    old=EliteWorldModelScorer(source,5,include_terminal_q=bool(kappa))
    new=DecomposedValue(source,5,kappa=kappa,capture_q=bool(kappa))
    before=torch.get_rng_state().clone();expected=old(z,a);actual=new(z,a)
    assert torch.equal(expected['scores'],actual['scores'])
    assert torch.equal(actual['prefix_reward'],actual['discounted_reward_sequence'].sum(1))
    assert torch.equal(before,torch.get_rng_state())
    if not kappa:assert source.agent.model.q_calls==0


def test_original_hybrid_with_audit_stays_identical():
    e,c=evaluator();b=torch.zeros(11,2);b[:,1]=1
    cfg=dict(objective_mode='tracking',record_candidates=True)
    scorer=lambda z,a,task=None:dict(scores=torch.linspace(-2,2,len(a)),prefix_reward=torch.zeros(len(a)))
    old=WMEliteMPPI(None,cfg,horizon=10,action_dim=2,device='cpu',wm_cfg=dict(weight=.5,include_terminal_q=True),scorer=scorer)
    new=CoordinatedMPPI(None,cfg,horizon=10,action_dim=2,device='cpu',options=dict(weight=.5,kappa=1,fusion='original'))
    new.scorer=scorer;new.audit_enabled=True;old.reset(17);new.reset(17)
    a=old.plan(torch.zeros(1,512),b,eval_mode=True,tracking_evaluator=e,tracking_context=c)
    r=new.plan(torch.zeros(1,512),b,eval_mode=True,tracking_evaluator=e,tracking_context=c)
    assert torch.equal(a.action,r.action) and torch.equal(a.final_mean,r.final_mean) and torch.equal(a.final_std,r.final_std)


def test_native_risk_off_never_calls_extra_wm():
    e,c=evaluator();e.cfg.update(native_road=True,native_risk_only=True,native_margin_m=.25);c=replace(c,native_road=line(20.))
    p=CoordinatedMPPI(None,dict(objective_mode='tracking'),horizon=10,action_dim=2,device='cpu',options=dict(weight=.5,kappa=1))
    p.scorer=Mock(side_effect=AssertionError('Untriggered risk'));r=p.plan(torch.zeros(1,512),torch.zeros(11,2),eval_mode=True,tracking_evaluator=e,tracking_context=c)
    assert r.metrics['wm_evaluated_candidates']==0 and r.metrics['iterations_completed']==0


@pytest.mark.parametrize('value',[torch.ones(8),torch.ones(8)+torch.arange(8)*1e-7,torch.full((8,),float('nan'))])
def test_fixed_scale_never_amplifies_noise_or_invalid_values(value):
    physical=torch.arange(8,dtype=torch.float32);pw=torch.softmax(.5*physical,0)
    result,info=calibrated_weights(physical,value,pw,beta=.5,options=dict(reliable=True,value_scale=1.,noise_floor=.01))
    assert torch.equal(result,pw) and not info['applied']


def test_unvalidated_reliability_exact_fallback_and_frozen_scale_formula():
    p=torch.linspace(-1,0,8);v=torch.arange(8,dtype=torch.float32);pw=torch.softmax(.5*p,0)
    result,info=calibrated_weights(p,v,pw,beta=.5,options=dict(reliable=False))
    assert torch.equal(result,pw)
    options=dict(reliable=True,value_scale=2.,noise_floor=.01,min_value_std=.01,relative_std_floor=.001,clip=2.,weight=.5,fusion='calibrated')
    result,info=calibrated_weights(p,v,pw,beta=.5,options=options)
    expected=torch.softmax(.5*(p-p.max())+.5*((v-v[p.argmax()])/2).clamp(-2,2),0)
    assert torch.equal(result,expected)
    assert torch.equal(torch.softmax(v,0),torch.softmax(v-v[0],0)) # common offset is not a new ranking


def test_physical_admission_checks_each_risk_not_only_total_cost():
    e=dict(score=np.array([0.,1.,1.1]),finite=np.ones(3,bool),road_cost=np.array([0.,0.,.01]),
        obstacle_cost=np.zeros(3),native_line_cost=np.zeros(3),native_clearance=np.ones(3))
    admitted=final_admission(e,1,cost_tolerance=.5)
    assert admitted.tolist()==[False,True,False] # candidate2 has better total score but worse road risk


def test_rank_direction_effective_pairs_ties_and_top1_regret():
    result=ranking([0,1,2],[0,1,2]);assert result['pair_accuracy']==1 and result['top1_regret']==0
    assert ranking([2,1,0],[0,1,2])['pair_accuracy']==0
    tied=ranking([1,1,1],[0,0,1]);assert tied['valid_pairs']==2 and tied['pair_accuracy']==.5
    assert tied['top1_regret']==pytest.approx(2/3) # tied predicted maxima not selected with future oracle


def test_early_native_termination_never_pads_future_rewards(monkeypatch):
    from Experiments.exp3.evaluation import engine
    monkeypatch.setattr(engine,'summarize',lambda rows:{})
    rows=[dict(environment_reward=2.,safety_cost=0.,collision=False,out_of_road=False,route_completion=.1),
          dict(environment_reward=-5.,safety_cost=1.,collision=True,out_of_road=False,route_completion=.11)]
    r=engine.window_metrics(rows,windows=[5,10,20],gamma=.9)
    assert all(x['valid_steps']==2 and x['early_terminated'] and x['crash'] for x in r)
    assert all(x['discounted_return']==2-.9*5 and x['cost']==1 for x in r)


def test_shadow_preserves_cpu_sampling_even_with_cuda_world_model():
    from types import SimpleNamespace
    from Experiments.exp3.scoring.local_mppi import clone_for
    cfg=dict(objective_mode='tracking')
    old=CoordinatedMPPI(None,cfg,horizon=10,action_dim=2,device='cpu',options=dict(weight=0))
    p=SimpleNamespace(device=torch.device('cuda'),local_mppi=old,evaluator=None,mppi_cfg=cfg)
    new=clone_for(p,dict(weight=0))
    assert new.device==old.device==torch.device('cpu')
    new.generator.set_state(old.generator.get_state())
    assert torch.equal(new.generator.get_state(),old.generator.get_state())
