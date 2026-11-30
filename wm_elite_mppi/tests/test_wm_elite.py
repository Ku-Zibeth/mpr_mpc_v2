"""Focused parity, feedback-action, terminal masking and elite-weight tests."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from mpr_mpc.planning.local_mppi import LocalMPPI
from mpr_mpc.planning.evaluator import TrajectoryWorldModelEvaluator
from wm_elite_mppi.local_mppi import WMEliteMPPI
from wm_elite_mppi.scoring import EliteWorldModelScorer, joint_elite_weights
from tests.test_tracking_mppi import evaluator
from tests.test_native_road import line


def plan(planner, e, context, baseline):
    return planner.plan(torch.zeros(1, 512), baseline, eval_mode=True,
                        tracking_evaluator=e, tracking_context=context)


@pytest.mark.parametrize("seed", [1, 17, 20261127])
def test_lambda_zero_exact_actions_distribution_sampling_and_no_wm(seed):
    e, c = evaluator()
    cfg = dict(objective_mode="tracking", record_candidates=True)
    original = LocalMPPI(None, cfg, horizon=10, action_dim=2, device="cpu")
    scorer = Mock(side_effect=AssertionError("Lambda=0 must never call WM"))
    new = WMEliteMPPI(None, cfg, horizon=10, action_dim=2, device="cpu",
                      wm_cfg=dict(weight=0), scorer=scorer)
    b = torch.zeros(11, 2)
    b[:, 0], b[:, 1] = .05, 1.
    original.reset(seed)
    new.reset(seed)
    a, r = plan(original, e, c, b), plan(new, e, c, b)
    for name in ("action", "selected_sequence", "final_mean", "final_std", "elite_values"):
        assert torch.equal(getattr(a, name), getattr(r, name))
    for x, y in zip(a.candidate_trace["iterations"], r.candidate_trace["iterations"]):
        assert torch.equal(x["actions"], y["actions"])
        assert torch.equal(x["scores"], y["scores"])
    assert torch.equal(original.generator.get_state(), new.generator.get_state())
    assert r.metrics["wm_evaluated_candidates"] == 0
    scorer.assert_not_called()


def test_only_physical_top8_feedback_actions_enter_wm_and_raw_parameters_update():
    e, c = evaluator()
    b = torch.zeros(11, 2)
    b[:, 1] = 1.
    seen = []
    def scorer(z, actions, *, task=None):
        seen.append(actions.clone())
        values = torch.linspace(-2, 2, len(actions))
        return dict(scores=values, prefix_reward=values)
    p = WMEliteMPPI(None, dict(objective_mode="tracking", record_candidates=True),
                   horizon=10, action_dim=2, device="cpu", wm_cfg=dict(weight=.5), scorer=scorer)
    p.reset(17)
    r = plan(p, e, c, b)
    assert len(seen) == 4 and r.metrics["wm_evaluated_candidates"] == 32
    for i, (trace, row) in enumerate(zip(r.candidate_trace["iterations"], r.iterations)):
        assert trace["actions"].shape == (65, 11, 2)
        indices = torch.topk(trace["scores"], 8).indices
        assert row["wm_elite"]["elite_indices"] == indices.tolist()
        physical = e.evaluate(trace["actions"], b, c)
        expected = torch.tensor(physical["applied_actions"], dtype=torch.float32)[indices]
        assert seen[i].shape == (8, 5, 2) and torch.equal(seen[i], expected)
        # Future feedback pedals differ; optimizer must not fit these controls.
        assert not torch.equal(seen[i][:, 1:, 1], trace["actions"][indices, 1:5, 1])
    final_trace = r.candidate_trace["iterations"][-1]
    record = r.iterations[-1]["wm_elite"]
    raw = final_trace["actions"][record["elite_indices"]]
    weights = torch.tensor(record["joint_weights"])
    expected_mean = (weights[:, None, None] * raw).sum(0)
    expected_mean = e.project(expected_mean[None], b)[0]
    assert torch.equal(r.final_mean, expected_mean)
    assert r.metrics["wm_elite_weight_l1"] > 0
    assert r.metrics["wm_elite_mean_update_l2"] > 0
    assert r.action[1] == b[0, 1] and abs(r.action[0] - b[0, 0]) <= .080001
    # Final selection is still the maximum PHYSICAL score and baseline guard.
    candidates = torch.stack(list(r.selection_candidates.values()))
    final = e.evaluate(candidates, b, c)
    assert -r.metrics["tracking_cost_selected"] >= final["score"][0] - 1e-8


@pytest.mark.parametrize("scores, reason", [
    (torch.ones(8), "flat_wm"),
    (torch.ones(8) + torch.arange(8) * 1e-7, "flat_wm"),
    (torch.tensor([float("nan")] + [1.] * 7), "invalid_wm"),
    (torch.full((8,), float("inf")), "invalid_wm"),
])
def test_invalid_or_noise_scale_scores_restore_exact_physical_weights(scores, reason):
    physical = torch.linspace(-4, 0, 8)
    weights = torch.softmax(.5 * (physical - physical.max()), dim=0)
    result, info = joint_elite_weights(physical, scores, weights, beta=.5, weight=1.)
    assert torch.equal(result, weights) and info["reason"] == reason


def test_relative_noise_floor_and_joint_formula():
    physical = torch.linspace(-4, 0, 8)
    weights = torch.softmax(.5 * (physical - physical.max()), dim=0)
    tiny = torch.arange(8) * .01 + 1000
    result, info = joint_elite_weights(physical, tiny, weights, beta=.5, weight=.5)
    assert torch.equal(result, weights) and not info["applied"]
    scores = torch.arange(8, dtype=torch.float32)
    result, info = joint_elite_weights(physical, scores, weights, beta=.5, weight=.5)
    expected = torch.softmax(.5 * (physical - physical.max()) +
                             .5 * (scores - scores.mean()) / scores.std(unbiased=False), dim=0)
    assert torch.equal(result, expected) and info["applied"]


class FakeModel:
    def __init__(self, terminal):
        self._termination = True if terminal else None
        self.reward_calls = self.next_calls = self.q_calls = 0
    def eval(self):
        return self
    def reward(self, z, actions, task):
        self.reward_calls += 1
        # num_bins=1: return symlog(2), never raw value/logits-as-reward.
        return torch.full((len(z), 1), float(np.log(3)))
    def next(self, z, actions, task):
        self.next_calls += 1
        return z + 1
    def termination(self, z, task):
        return (z[:, :1] >= 2).float()
    def pi(self, z, task):
        torch.randn(len(z), 2)  # ignored sample must not alter rollout RNG
        return torch.ones(len(z), 2), {"mean": torch.zeros(len(z), 2)}
    def Q(self, z, action, task, return_type):
        self.q_calls += 1
        assert return_type == "all" and torch.equal(action, torch.zeros_like(action))
        return torch.full((5, len(z), 1), float(np.log(11)))


def fake_source(terminal):
    cfg = SimpleNamespace(multitask=False, latent_dim=2, action_dim=2, episodic=True, num_bins=1)
    agent = SimpleNamespace(model=FakeModel(terminal), cfg=cfg, device=torch.device("cpu"), discount=.9)
    return TrajectoryWorldModelEvaluator(agent, 10)


def test_short_reward_decoding_discount_and_identical_native_termination_no_q():
    source = fake_source(True)
    scorer = EliteWorldModelScorer(source, 5)
    result = scorer(torch.zeros(1, 2), torch.zeros(8, 5, 2))
    assert torch.allclose(result["scores"], torch.full((8,), 2 + .9 * 2))
    assert source.agent.model.q_calls == 0
    assert source.agent.model.reward_calls == source.agent.model.next_calls == 5


def test_full_return_q_is_explicit_deterministic_and_does_not_advance_rng():
    source = fake_source(False)
    scorer = EliteWorldModelScorer(source, 5, include_terminal_q=True)
    before = torch.random.get_rng_state().clone()
    result = scorer(torch.zeros(1, 2), torch.zeros(8, 5, 2))
    expected = sum(2 * .9**k for k in range(5)) + .9**5 * 10
    assert torch.allclose(result["scores"], torch.full((8,), expected))
    assert source.agent.model.q_calls == 1 and torch.equal(before, torch.random.get_rng_state())


def test_native_risk_trigger_unchanged_no_wm_or_search_when_inactive():
    e, c = evaluator()
    e.cfg.update(native_road=True, native_risk_only=True, native_margin_m=.25)
    c = replace(c, native_road=line(20.))
    scorer = Mock(side_effect=AssertionError("Inactive risk must not query WM"))
    p = WMEliteMPPI(None, dict(objective_mode="tracking"), horizon=10, action_dim=2,
                   device="cpu", wm_cfg=dict(weight=.5), scorer=scorer)
    b = torch.zeros(11, 2)
    r = plan(p, e, c, b)
    assert r.baseline_selected and torch.equal(r.action, b[0])
    assert r.metrics["iterations_completed"] == r.metrics["wm_evaluated_candidates"] == 0
    scorer.assert_not_called()


def test_five_group_failure_matrix_and_summary_pairing(tmp_path, monkeypatch):
    import csv
    import tools.run_native_ablation100 as paired
    from wm_elite_mppi.run_suite import group_definitions, export_group_failures
    groups = group_definitions([.25, .5, 1.], .5)
    assert len(groups) == 5
    monkeypatch.setattr(paired, "VARIANTS", tuple((label, "full_mpr_mpc") for label, _, _ in groups))
    rows = [dict(configuration=label, episode=1, scenario=17, final_success=0.,
                 episode_crash=1., episode_out_of_road=0., end_reason="arrive_dest")
            for label, _, _ in groups]
    export_group_failures(paired.export_failures, tmp_path, rows, groups)
    with (tmp_path / "failures/failure_matrix.csv").open() as stream:
        matrix = list(csv.DictReader(stream))
    assert matrix[0]["completed_groups"] == "5" and matrix[0]["all_failed"] == "1"
