"""Tracking MPPI with a configurable physical objective and no learned scoring."""
from Experiments.exp3.scoring.local_mppi import CoordinatedMPPI
from planning.tracking_evaluator import TrackingTrajectoryEvaluator


class WeightedRulesMPPI(CoordinatedMPPI):
    def __init__(self, evaluator, cfg, *, horizon, action_dim, device, options):
        self.physical_weights = TrackingTrajectoryEvaluator.resolve_cost_weights(
            options['physical_cost_weights'])
        super().__init__(evaluator, cfg, horizon=horizon, action_dim=action_dim,
                         device=device, options={'weight': 0., 'kappa': 0., 'fusion': 'original'})

    def plan(self, *args, **kwargs):
        evaluator = kwargs['tracking_evaluator']
        original = evaluator.cost_weights
        evaluator.cost_weights = self.physical_weights
        try:
            return super().plan(*args, **kwargs)
        finally:
            evaluator.cost_weights = original
