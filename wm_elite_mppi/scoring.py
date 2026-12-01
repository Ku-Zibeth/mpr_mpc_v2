"""Frozen, batched WM scoring of feedback-applied physical Top-K actions."""
from __future__ import annotations

import torch
from mpr_mpc.planning.evaluator import TrajectoryWorldModelEvaluator, td_math


class EliteWorldModelScorer:
    def __init__(self, source_evaluator, horizon, *, include_terminal_q=False):
        self.horizon = int(horizon)
        self.include_terminal_q = bool(include_terminal_q)
        # Reuse discount and terminal-Q definitions, with the PHYSICAL horizon.
        self.evaluator = TrajectoryWorldModelEvaluator(source_evaluator.agent, self.horizon)

    @torch.no_grad()
    def __call__(self, z0, applied_actions, *, task=None):
        agent = self.evaluator.agent
        model = agent.model
        actions = applied_actions.to(agent.device, dtype=torch.float32)
        if actions.ndim != 3 or actions.shape[1:] != (self.horizon, int(agent.cfg.action_dim)):
            raise ValueError("WM elites require [K, physical_H, action_dim] applied_actions")
        if not torch.isfinite(actions).all() or (actions.abs() > 1 + 1e-6).any():
            raise ValueError("Feedback applied_actions must be finite normalized controls")
        z = z0.to(agent.device).reshape(-1, int(agent.cfg.latent_dim))
        if z.shape[0] != 1:
            raise ValueError("Each planning call must reuse exactly one encoded current state")
        z = z.expand(len(actions), -1)
        discount_step = self.evaluator._discount(task, actions)
        discount = actions.new_ones((len(actions), 1))
        terminated = actions.new_zeros((len(actions), 1))
        reward_return = actions.new_zeros((len(actions), 1))
        model.eval()
        for step in range(self.horizon):
            action = actions[:, step]
            reward = td_math.two_hot_inv(model.reward(z, action, task), agent.cfg)
            reward_return += discount * (1 - terminated) * reward
            z = model.next(z, action, task)
            discount *= discount_step
            if bool(agent.cfg.episodic) and getattr(model, "_termination", None) is not None:
                terminated = (terminated + (model.termination(z, task) > .5)).clamp_max(1)
        score = reward_return.clone()
        discounted_q = torch.zeros_like(reward_return)
        if self.include_terminal_q:
            # Deterministic actor mean, all-Q ensemble mean; no random pair or
            # unused policy sample may perturb the frozen SAC/environment RNG.
            q, _, _, _ = self.evaluator._terminal_prediction(
                z, actions, task, "policy_mean", "ensemble_mean", None, False)
            discounted_q = discount * (1 - terminated) * q
            score += discounted_q
        return dict(scores=score.squeeze(-1), prefix_reward=reward_return.squeeze(-1),
                    discounted_terminal_q=discounted_q.squeeze(-1))


def joint_elite_weights(physical_scores, wm_scores, physical_weights, *, beta, weight,
                        min_score_std=.01, relative_std_floor=.001):
    """Exact physical fallback for lambda=0, invalid, or near-constant WM scores.

    The floors are explicit noise guards in decoded-return units, not learned
    calibration or evidence that the WM ranks candidates correctly.
    """
    if weight == 0:
        return physical_weights, dict(applied=False, reason="lambda_zero", score_std=0., scale_floor=0.)
    if wm_scores.shape != physical_scores.shape:
        raise ValueError("One WM score per physical elite is required")
    if not torch.isfinite(wm_scores).all():
        return physical_weights, dict(applied=False, reason="invalid_wm", score_std=0., scale_floor=0.)
    spread = wm_scores.std(unbiased=False)
    floor = max(float(min_score_std), float(relative_std_floor) * float(wm_scores.abs().mean()))
    info = dict(applied=False, reason="flat_wm", score_std=float(spread), scale_floor=floor)
    if float(spread) <= floor:
        return physical_weights, info
    normalized = (wm_scores - wm_scores.mean()) / spread
    logits = beta * (physical_scores - physical_scores.max()) + weight * normalized
    weights = torch.softmax(logits, dim=0)
    if not torch.isfinite(weights).all():
        return physical_weights, {**info, "reason": "invalid_weights"}
    return weights, {**info, "applied": True, "reason": "joint"}
