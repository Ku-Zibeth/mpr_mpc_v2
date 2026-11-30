"""Only replace Tracking MPPI's elite weights; inherit all sampling/selection."""
from __future__ import annotations

from dataclasses import replace
import math
import time

import torch
from mpr_mpc.planning.local_mppi import LocalMPPI
from .scoring import EliteWorldModelScorer, joint_elite_weights


class _TrackingCapture:
    """Expose already-computed physical rollouts, never re-predict candidates."""
    def __init__(self, evaluator):
        self.evaluator = evaluator
        self.last = None

    def __getattr__(self, name):
        return getattr(self.evaluator, name)

    def evaluate(self, actions, baseline, context):
        self.last = self.evaluator.evaluate(actions, baseline, context)
        return self.last


class WMEliteMPPI(LocalMPPI):
    def __init__(self, evaluator, cfg, *, horizon, action_dim, device, wm_cfg, scorer=None):
        super().__init__(evaluator, cfg, horizon=horizon, action_dim=action_dim, device=device)
        if self.objective_mode != "tracking":
            raise ValueError("WM elite weighting is an opt-in Tracking MPPI experiment only")
        self.wm_cfg = dict(wm_cfg)
        self.wm_weight = float(self.wm_cfg.get("weight", 0.))
        self.min_score_std = float(self.wm_cfg.get("min_score_std", .01))
        self.relative_std_floor = float(self.wm_cfg.get("relative_std_floor", .001))
        self.include_terminal_q = bool(self.wm_cfg.get("include_terminal_q", False))
        if any(not math.isfinite(v) or v < 0 for v in
               (self.wm_weight, self.min_score_std, self.relative_std_floor)) or self.min_score_std <= 0:
            raise ValueError("Lambda and normalization noise guards must be finite/nonnegative")
        self.scorer = scorer
        self.records = []
        self._capture = None
        self.last_inputs = None

    @torch.no_grad()
    def plan(self, z_t, baseline, *, eval_mode, task=None, tracking_evaluator=None,
             tracking_context=None, **kwargs):
        if tracking_evaluator is None or tracking_context is None:
            raise ValueError("Original tracking context is required")
        self.records = []
        self._z0, self._task = z_t, task
        self._capture = _TrackingCapture(tracking_evaluator)
        self.last_inputs = dict(z_t=z_t, baseline=baseline, eval_mode=eval_mode, task=task,
                                tracking_evaluator=tracking_evaluator, tracking_context=tracking_context,
                                generator_state=self.generator.get_state().clone())
        if self.wm_weight > 0 and self.scorer is None:
            self.scorer = EliteWorldModelScorer(self.evaluator, tracking_evaluator.horizon,
                                               include_terminal_q=self.include_terminal_q)
        result = super().plan(z_t, baseline, eval_mode=eval_mode, task=task,
                              tracking_evaluator=self._capture, tracking_context=tracking_context, **kwargs)
        count = len(self.records)
        wm_count = sum(record["wm_candidates"] for record in self.records)
        metrics = dict(result.metrics, wm_elite_enabled=1., wm_elite_weight=self.wm_weight,
                       wm_elite_terminal_q=float(self.include_terminal_q), wm_elite_updates=float(count),
                       wm_evaluated_candidates=float(wm_count), wm_elite_candidates=float(wm_count),
                       wm_elite_rollout_ms=sum(r["wm_rollout_ms"] for r in self.records))
        for key in ("weight_l1", "mean_update_l2", "std_update_l2", "first_steer_update_abs",
                    "score_std", "applied", "fallback", "prefix_reward_mean"):
            metrics[f"wm_elite_{key}"] = sum(float(r[key]) for r in self.records) / max(count, 1)
        iterations = [{**row, "wm_elite": record}
                      for row, record in zip(result.iterations, self.records)]
        return replace(result, metrics=metrics, iterations=iterations,
                       evaluation={**result.evaluation, "wm_elite_weight": self.wm_weight,
                                   "wm_elite_terminal_q": self.include_terminal_q,
                                   "wm_uses_feedback_applied_actions": True,
                                   "final_selection_objective": "unchanged_physical_cost"})

    def _update_distribution(self, actions, values):
        # Top-K is selected ONLY from the unmodified physical scores.
        indices, elite, physical_weights = self._elite_weights(values)
        selected = actions[indices]
        weights = physical_weights
        info = dict(applied=False, reason="lambda_zero", score_std=0., scale_floor=0.)
        elapsed = 0.
        wm_candidates = 0
        prefix_mean = 0.
        wm_score_rows = []
        if self.wm_weight > 0:
            applied = actions.new_tensor(self._capture.last["applied_actions"])[indices]
            started = time.perf_counter()
            wm = self.scorer(self._z0, applied, task=self._task)
            # One batch and one result transfer per iteration; no observation encoding.
            scores = wm["scores"].detach().to(device=values.device, dtype=values.dtype)
            prefix = wm["prefix_reward"].detach().to(values.device)
            elapsed = 1000 * (time.perf_counter() - started)
            wm_candidates = len(indices)
            beta = self.temperature if self.temperature_definition == "inverse" else 1 / self.temperature
            weights, info = joint_elite_weights(elite, scores, physical_weights, beta=beta,
                weight=self.wm_weight, min_score_std=self.min_score_std,
                relative_std_floor=self.relative_std_floor)
            prefix_mean = float(prefix.mean()) if torch.isfinite(prefix).all() else 0.
            wm_score_rows = [float(x) if math.isfinite(float(x)) else None for x in scores]
        # Distribution updates use sampled parameters, NOT feedback applied_actions.
        mean = (weights[:, None, None] * selected).sum(0)
        std = (weights[:, None, None] * (selected - mean[None]).square()).sum(0).sqrt()
        std = std.clamp(self.min_std_vector, self.max_std_vector)
        physical_mean = (physical_weights[:, None, None] * selected).sum(0)
        physical_std = (physical_weights[:, None, None] * (selected - physical_mean[None]).square()).sum(0).sqrt()
        physical_std = physical_std.clamp(self.min_std_vector, self.max_std_vector)
        self.records.append(dict(elite_indices=indices.tolist(), physical_weights=physical_weights.tolist(),
            joint_weights=weights.tolist(), wm_scores=wm_score_rows, wm_candidates=wm_candidates,
            wm_rollout_ms=elapsed, weight_l1=float((weights - physical_weights).abs().sum()),
            mean_update_l2=float((mean - physical_mean).norm()),
            std_update_l2=float((std - physical_std).norm()),
            first_steer_update_abs=float((mean[0, 0] - physical_mean[0, 0]).abs()),
            score_std=info["score_std"], scale_floor=info["scale_floor"],
            applied=float(info["applied"]), fallback=float(self.wm_weight > 0 and not info["applied"]),
            reason=info["reason"], prefix_reward_mean=prefix_mean))
        return mean, std, elite
