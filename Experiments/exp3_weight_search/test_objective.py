from unittest.mock import Mock

import numpy as np
import torch

from mpr_mpc.planning.local_mppi import LocalMPPI
from tests.test_tracking_mppi import evaluator
from Experiments.exp3_weight_search.objective import JointTrackingMPPI, relative_score


def planner(reward=1., q=.25):
    return JointTrackingMPPI(None, dict(objective_mode='tracking', record_candidates=True),
        horizon=10, action_dim=2, device='cpu', options={'joint_objective': dict(
            physical_scale=.02, reward_scale=.01, q_scale=.1, reward_weight=reward, q_weight=q)})


def test_zero_learned_weights_preserve_original_tracking_search():
    e, context = evaluator()
    baseline = torch.zeros(11, 2)
    baseline[:, 0] = .05
    old = LocalMPPI(None, dict(objective_mode='tracking', record_candidates=True),
                    horizon=10, action_dim=2, device='cpu')
    joint = planner(reward=0., q=0.)
    joint.scorer = Mock(side_effect=AssertionError('Physical mode emitted a WM query'))
    for p in (old, joint):
        p.reset(17)
    outputs = [p.plan(torch.zeros(1, 512), baseline, eval_mode=True, tracking_evaluator=e,
                      tracking_context=context) for p in (old, joint)]
    for field in ('action', 'selected_sequence', 'final_mean', 'final_std'):
        assert torch.equal(*(getattr(o, field) for o in outputs))
    assert torch.equal(old.generator.get_state(), joint.generator.get_state())


def test_final_action_can_change_and_original_admission_is_respected():
    p = planner()
    p._z0 = p._task = None
    p.scorer = Mock(return_value=dict(prefix_reward=torch.tensor([1., 1., 1.015]),
        discounted_terminal_q=torch.tensor([2., 2., 2.1])))
    applied = np.zeros((3, 5, 2), dtype=np.float32)
    applied[2, :, 0] = .05
    final = {'score': np.array([-.3, -.29, -.31]), 'applied_actions': applied}
    arguments = dict(baseline_value=-.3, native_active=True, error=None)
    assert p._select_tracking_candidate(final, [True, True, True], **arguments) == 2
    assert torch.equal(p.scorer.call_args.args[1], torch.from_numpy(applied))
    assert p._select_tracking_candidate(final, [True, True, False], **arguments) == 1
    p.scorer.return_value['discounted_terminal_q'][2] = float('nan')
    assert p._select_tracking_candidate(final, [True, True, True], **arguments) == 1
    assert p.final_stats['joint_final_valid'] == 0.


def test_same_candidate_joint_score_does_not_depend_on_other_candidates():
    p = planner()
    physical = torch.tensor([0., -.01, -.02, -5.])
    reward = torch.tensor([1., 1.01, 2., 500.])
    q = torch.tensor([3., 2.9, 3.1, 900.])
    full, valid = relative_score(physical, reward, q, p.joint)
    subset, _ = relative_score(physical[:3], reward[:3], q[:3], p.joint)
    assert valid and torch.equal(full[:3], subset)
    torch.testing.assert_close(full[:3], torch.tensor([0., .005, .025]))
