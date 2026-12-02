import numpy as np
import pytest
import torch

from Experiments.exp3_physical_rules.planner import WeightedRulesMPPI
from mpr_mpc.planning.local_mppi import LocalMPPI
from tests.test_tracking_mppi import evaluator


def test_explicit_defaults_match_and_steering_rate_isolated():
    physical, context = evaluator()
    baseline = torch.zeros(11, 2)
    batch = torch.stack((baseline, baseline.clone()))
    batch[1, :5, 0] = torch.tensor([.04, -.04, .04, -.04, .04])
    default = physical.evaluate(batch, baseline, context)
    physical.cost_weights = physical.resolve_cost_weights(physical.DEFAULT_COST_WEIGHTS)
    assert np.array_equal(physical.evaluate(batch, baseline, context)['score'], default['score'])
    physical.cost_weights = physical.resolve_cost_weights({'steering_rate': .03})
    adjusted = physical.evaluate(batch, baseline, context)
    np.testing.assert_array_equal(default['states'], adjusted['states'])
    np.testing.assert_array_equal(default['applied_actions'], adjusted['applied_actions'])
    np.testing.assert_allclose(adjusted['score']-default['score'], [0., -.02*(.25+4)/5])
    with pytest.raises(ValueError):
        physical.resolve_cost_weights({'road': float('nan')})


def test_rules_only_changes_cost_and_restores_shared_evaluator():
    physical, context = evaluator()
    cfg = dict(objective_mode='tracking', record_candidates=True)
    base = torch.zeros(11, 2)
    base[:, 0] = .05
    default = LocalMPPI(None,cfg,horizon=10,action_dim=2,device='cpu')
    rule = WeightedRulesMPPI(None,cfg,horizon=10,action_dim=2,device='cpu',
                            options={'physical_cost_weights': {}})
    for mppi in (rule,default):
        mppi.reset(17)
    original=physical.cost_weights
    args=dict(eval_mode=True,tracking_evaluator=physical,tracking_context=context)
    a=rule.plan(torch.zeros(1,512),base,**args)
    b=default.plan(torch.zeros(1,512),base,**args)
    assert a.metrics['wm_evaluated_candidates']==0
    assert torch.equal(a.action,b.action) and torch.equal(a.final_mean,b.final_mean)
    assert torch.equal(rule.generator.get_state(),default.generator.get_state())
    assert physical.cost_weights is original
