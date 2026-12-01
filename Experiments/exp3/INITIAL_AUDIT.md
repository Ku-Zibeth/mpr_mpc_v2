# Experiment 3 initial audit

HEAD `9055d88507c1dbb3e6c9b29646bf89b44aeeb486`; checkpoint SHA `4d0f1d43749794d1d1c28533309cbe75bc3712d25a92936ca7b477c30014810a`. Existing uncommitted Experiments directory is preserved; production files/weights are not edited.

## Actual implementation

Physical Top-8 from 64+1 Gaussian candidates, 4 iterations, AR(1), ±0.08 steering, 5 physical steps, original feedback Tracker and native road costs. WM receives feedback-applied controls; sampled parameters still update the distribution. Original Hybrid uses lambda=0.5, five decoded discounted rewards plus actor-mean/full-ensemble terminal Q; softmax combines original physical logits with guarded within-elite Z-score. Final Baseline/Mean/Best Sample selection remains physical. The default WM module YAML is reward-only: full-Q is explicitly enabled for P1.

## Existing paired historical evidence

[
  {
    "configuration": "A_tracking_lambda0",
    "episodes": "100",
    "success": "0.9",
    "crash": "0.09",
    "out_of_road": "0.04",
    "route_completion": "0.9715247827715772",
    "reward": "349.71619800050416",
    "actual_discounted_return": "143.11799402628105",
    "planning_p95_ms": "167.55023297155276",
    "action_change_rate_vs_original": "0.0"
  },
  {
    "configuration": "B_reward_lambda0p25",
    "episodes": "100",
    "success": "0.86",
    "crash": "0.1",
    "out_of_road": "0.06",
    "route_completion": "0.9680874623555532",
    "reward": "348.25663516661757",
    "actual_discounted_return": "143.0958415800509",
    "planning_p95_ms": "184.44261846598238",
    "action_change_rate_vs_original": "0.05005107252298264"
  },
  {
    "configuration": "B_reward_lambda0p5",
    "episodes": "100",
    "success": "0.89",
    "crash": "0.09",
    "out_of_road": "0.04",
    "route_completion": "0.9697769671514432",
    "reward": "350.58367238926775",
    "actual_discounted_return": "143.3440351421718",
    "planning_p95_ms": "187.00388948200273",
    "action_change_rate_vs_original": "0.0649616368286445"
  },
  {
    "configuration": "B_reward_lambda1",
    "episodes": "100",
    "success": "0.87",
    "crash": "0.12",
    "out_of_road": "0.03",
    "route_completion": "0.9727501990979249",
    "reward": "349.7590347002444",
    "actual_discounted_return": "143.5359141916638",
    "planning_p95_ms": "190.53627459798005",
    "action_change_rate_vs_original": "0.07223360655737705"
  },
  {
    "configuration": "C_full_return_lambda0p5",
    "episodes": "100",
    "success": "0.9",
    "crash": "0.07",
    "out_of_road": "0.05",
    "route_completion": "0.9672456290909774",
    "reward": "349.69145010403736",
    "actual_discounted_return": "143.07244654458052",
    "planning_p95_ms": "196.45945761585614",
    "action_change_rate_vs_original": "0.04696273608984176"
  }
]

These fixed 100 maps are regression/development history, never a new independent test. Physical strict success was 90%; lambda=.5 reward-only 89%; full-Q 90%. This is limited/no demonstrated success gain, not proof that score differences are useful.

## Evidence-based hypotheses

The original guard rejects near-constant predictions, and full terminal Q makes its relative floor depend on a large absolute continuation value. Z-score ignores absolute discriminability after passing the guard. Terminal TD-MPC2 actor continuation differs from Lattice+SAC. Distribution changes can be attenuated by final physical selection; their rates must be measured, not presumed. Candidate first actions may be duplicates even with different future parameters. Five-step labels and H1/common-Physical continuation labels must stay distinct.

## Exp2/5 reuse and resources

Reuse exact reset/action-prefix replay, actual geometry, signed body distances, phase timings, private sampler snapshots, high float32 precision and cluster statistics. Existing formal Exp2/5 processes are not stopped or modified; overlapping resource usage is logged and latency cannot be labelled uncontended.

## Pre-registered decision boundary

20 new development maps, 30 validation maps, 100 held-out maps, original100 regression; split seed20261130. At least100 decision states, 60 real-labelled development states. Primary labels: first-action intervention plus common frozen Lattice+SAC+Physical continuation for20 steps; sequence labels: actual feedback with original sampled steering offsets for5 steps. Earliest risk origins spaced25 control steps, plus fixed ordinary25/75/125/175/225, without examining score disagreement or realized gains. No risk trigger is forced.

Primary ranking ties use actual return epsilon1e-4, score epsilon1e-6; map-cluster bootstrap5000. Eligible value requires >=10 represented maps, pair accuracy >=.55 with95% lower>.5, and an improved Top-1 regret against physical on development. Conservative Q is considered only if ensemble disagreement correlates with real ranking error. No validated value -> stop hybrid tuning and lock P0; complete the preregistered held-out negative/mechanism comparison without any further tuning. This is the executable config policy, not an invitation to deploy an unsupported hybrid. Safety screening permits no point increase in crash/OOR/mean cost; 3pp strict-success gain is a target, never a forced outcome.

Training range recorded by checkpoint: {"use_render": false, "image_observation": false, "manual_control": false, "discrete_action": false, "action_check": false, "start_seed": 10000, "num_scenarios": 2000, "map": 3, "traffic_density": 0.1, "random_traffic": false, "accident_prob": 0.8, "remove_crashed_traffic_vehicle": false, "horizon": 1000, "truncate_as_terminate": false, "physics_world_step_size": 0.02, "decision_repeat": 5, "out_of_road_done": true, "crash_vehicle_done": false, "crash_object_done": false, "cost_to_reward": false, "success_reward": 10.0, "out_of_road_penalty": 8.0, "crash_vehicle_penalty": 1.0, "crash_object_penalty": 1.0, "crash_vehicle_cost": 1.0, "crash_object_cost": 1.0, "out_of_road_cost": 1.0, "driving_reward": 1.0, "speed_reward": 0.12, "use_risk_field_reward": true, "risk_field_reward_scale": 25.0, "enable_idm_lane_change": true, "disable_idm_deceleration": false, "out_of_road_mode": "legacy", "out_of_road_warning_limit": 5, "out_of_road_warning_penalty": 1.0, "out_of_road_warning_cost": 1.0, "out_of_road_recovery_steps": 15, "out_of_road_terminate_after_budget": true, "log_level": 50, "vehicle_config": {"enable_reverse": false, "lidar": {"num_lasers": 240, "distance": 50, "num_others": 0, "gaussian_noise": 0.0, "dropout_prob": 0.0, "add_others_navi": false}}}. New map ranges are7100000–7199999,7200000–7299999,7300000–7399999, excluding all observed local IDs. Unrecorded/deleted history cannot be proven absent; independence is scoped to the audited registry.
