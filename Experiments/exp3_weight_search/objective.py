"""One baseline-relative objective for elite weights and final action selection."""
from dataclasses import replace
import math
import time

import numpy as np
import torch

from wm_elite_mppi.local_mppi import WMEliteMPPI


def relative_score(physical, reward, terminal_q, options, *, baseline=0):
    """Return physical score units so zero learned weights preserve temperature.

    Fixed scales come from development Top-8 dispersion, with a reward noise
    floor. Anchoring to the SAC baseline makes clipping pool-independent.
    """
    score = physical.clone()
    if not torch.isfinite(physical).all():
        return score, False
    terms = torch.zeros_like(score)
    for feature, name in [(reward, 'reward'), (terminal_q, 'q')]:
        weight = options[name + '_weight']
        if not weight:
            continue
        if not torch.isfinite(feature).all():
            return score, False
        distance = (feature - feature[baseline]) / options[name + '_scale']
        terms += weight * distance.clamp(-2, 2)
    return score + options['physical_scale'] * terms, True


class JointTrackingMPPI(WMEliteMPPI):
    """Keep physical Top-8 and the original three final proposals."""
    def __init__(self, evaluator, cfg, *, horizon, action_dim, device, options):
        self.joint = joint = dict(options['joint_objective'])
        for key in ('reward_weight', 'q_weight', 'physical_scale', 'reward_scale', 'q_scale'):
            value = float(joint[key])
            if not math.isfinite(value) or value < 0 or (key.endswith('_scale') and value == 0):
                raise ValueError(f'Invalid joint objective {key}: {value}')
            joint[key] = value
        super().__init__(evaluator, cfg, horizon=horizon, action_dim=action_dim, device=device,
                         wm_cfg=dict(weight=joint['reward_weight'] + joint['q_weight'],
                                     include_terminal_q=joint['q_weight'] > 0))

    def plan(self, *args, **kwargs):
        self.final_stats = {}
        result = super().plan(*args, **kwargs)
        metrics = dict(result.metrics, **self.final_stats)
        metrics['wm_evaluated_candidates'] += self.final_stats.get('exp3_extra_final_wm_candidates', 0.)
        metrics['local_planning_time_ms'] = metrics['exp3_local_planning_ms'] = metrics['planning_time_ms']
        return replace(result, metrics=metrics, evaluation=dict(
            result.evaluation, world_model_Q_used=self.include_terminal_q,
            final_selection_objective='physical_plus_reward_plus_q', joint_objective=self.joint))

    def _score(self, physical, applied, baseline):
        wm = self.scorer(self._z0, applied, task=self._task)
        components = torch.stack((wm['prefix_reward'], wm['discounted_terminal_q'])).to(physical)
        return relative_score(physical, *components, self.joint, baseline=baseline), components

    def _update_distribution(self, actions, values):
        if self.wm_weight == 0:
            return super()._update_distribution(actions, values)
        indices, elite, physical_weights = self._elite_weights(values)
        selected = actions[indices]
        positions = indices.tolist()
        baseline = positions.index(0) if 0 in positions else len(positions)
        if baseline == len(positions):
            positions.append(0)
        physical = values[positions]
        applied = actions.new_tensor(self._capture.last['applied_actions'][positions])
        started = time.perf_counter()
        (scores, valid), components = self._score(physical, applied, baseline)
        elapsed = 1000 * (time.perf_counter() - started)
        weights = self._weights(scores[:len(indices)]) if valid else physical_weights
        mean = (weights[:, None, None] * selected).sum(0)
        std = (weights[:, None, None] * (selected - mean).square()).sum(0).sqrt()
        std = std.clamp(self.min_std_vector, self.max_std_vector)
        base_mean = (physical_weights[:, None, None] * selected).sum(0)
        base_std = (physical_weights[:, None, None] * (selected - base_mean).square()).sum(0).sqrt()
        base_std = base_std.clamp(self.min_std_vector, self.max_std_vector)
        self.records.append(dict(elite_indices=indices.tolist(), physical_weights=physical_weights.tolist(),
            joint_weights=weights.tolist(), wm_candidates=len(positions), wm_rollout_ms=elapsed,
            weight_l1=float((weights - physical_weights).abs().sum()),
            mean_update_l2=float((mean - base_mean).norm()), std_update_l2=float((std - base_std).norm()),
            first_steer_update_abs=float((mean[0, 0] - base_mean[0, 0]).abs()),
            score_std=float(scores.std(unbiased=False)), applied=float(valid), fallback=float(not valid),
            prefix_reward_mean=float(components[0].mean()) if valid else 0.))
        return mean, std, elite

    def _select_tracking_candidate(self, final, admitted, *, baseline_value, native_active, error):
        arguments = dict(baseline_value=baseline_value, native_active=native_active, error=error)
        physical_choice = super()._select_tracking_candidate(final, admitted, **arguments)
        physical = np.asarray(final['score'])
        if not self.wm_weight or not native_active or error is not None or not np.isfinite(physical).all():
            return physical_choice
        started = time.perf_counter()
        (scores, valid), components = self._score(torch.as_tensor(physical, device=self.device),
            torch.as_tensor(final['applied_actions'], device=self.device, dtype=torch.float32), 0)
        selected = physical_choice
        if valid:
            values = scores.cpu().numpy()
            selected = int(np.argmax(np.where(admitted, values, -np.inf)))
            if values[selected] <= values[0] + 1e-8:
                selected = 0
        values = scores.cpu()
        self.final_stats = dict(exp3_extra_final_wm_candidates=float(len(physical)),
            exp3_extra_final_wm_ms=1000 * (time.perf_counter() - started),
            joint_final_valid=float(valid), joint_final_source_changed=float(selected != physical_choice),
            joint_final_score_gain=float(values[selected] - values[0]),
            joint_final_physical_gain=float(physical[selected] - physical[0]),
            joint_final_reward_gain=float(components[0, selected] - components[0, 0]) if valid else 0.,
            joint_final_q_gain=float(components[1, selected] - components[1, 0]) if valid else 0.)
        return selected
