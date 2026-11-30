"""Paired lambda sweep on the unchanged retained checkpoint and environment."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from omegaconf import OmegaConf
import evaluate_model_suite as suite
import tools.run_native_ablation100 as paired
from common.seed import set_seed
from mpr_mpc.planning.local_mppi import LocalMPPI
from wm_elite_mppi.local_mppi import WMEliteMPPI
from evaluation_statistics import paired_comparisons


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def group_definitions(weights, full_weight):
    values = list(weights) + ([] if full_weight is None else [full_weight])
    if any(not math.isfinite(v) or v <= 0 for v in values) or len(set(weights)) != len(weights):
        raise ValueError("Use unique positive lambda values; A already supplies lambda=0")
    def suffix(weight):
        return format(weight, ".6g").replace(".", "p")
    groups = [("A_tracking_lambda0", 0., False)]
    groups.extend((f"B_reward_lambda{suffix(weight)}", weight, False) for weight in weights)
    if full_weight is not None:
        groups.append((f"C_full_return_lambda{suffix(full_weight)}", full_weight, True))
    if len({g[0] for g in groups}) != len(groups):
        raise ValueError("Lambda values produce ambiguous group names")
    return groups


def install_experimental_agent(original_factory, active, shadow_every):
    def factory(cfg, env):
        agent = original_factory(cfg, env)
        planner = agent.planner
        old = planner.local_mppi
        experimental = WMEliteMPPI(old.evaluator, planner.mppi_cfg, horizon=old.horizon,
            action_dim=old.action_dim, device=old.device, wm_cfg=active["wm_cfg"])
        planner.local_mppi = experimental
        shadow = LocalMPPI(old.evaluator, planner.mppi_cfg, horizon=old.horizon,
                           action_dim=old.action_dim, device=old.device)
        act = agent.act
        counter = [0]

        def audited_act(obs, *args, **kwargs):
            if kwargs.get("t0", False):
                counter[0] = 0
            action = act(obs, *args, **kwargs)
            result = agent.last_plan
            if result is None or not result.stage.use_mppi:
                return action
            counter[0] += 1
            result.metrics["mppi/wm_shadow_checked"] = 0.
            result.metrics["mppi/wm_shadow_ms"] = 0.
            result.metrics["mppi/wm_action_changed_vs_sac"] = float(
                result.metrics.get("mppi/first_action_delta_norm", 0.) > 1e-6)
            if shadow_every and counter[0] % shadow_every == 0:
                inputs = dict(experimental.last_inputs)
                shadow.generator.set_state(inputs.pop("generator_state"))
                started = time.perf_counter()
                original = shadow.plan(**inputs)
                elapsed = 1000 * (time.perf_counter() - started)
                difference = float((original.action - action.to(original.action.device)).norm())
                result.metrics.update({"mppi/wm_shadow_checked": 1., "mppi/wm_shadow_ms": elapsed,
                    "mppi/wm_action_delta_vs_original": difference,
                    "mppi/wm_action_changed_vs_original": float(difference > 1e-6)})
            # Coordinator timing was completed by act(); shadow audit is offline
            # instrumentation, separately reported rather than hidden in latency.
            result.metrics["mppi/wm_planning_including_shadow_ms"] = (
                result.metrics["mpr/total_planning_ms"] + result.metrics["mppi/wm_shadow_ms"])
            return action

        agent.act = audited_act
        return agent
    return factory


def export_group_failures(original_export, out, rows, groups):
    """Keep the shared export schema, with the experiment's actual group count."""
    original_export(out, rows)
    path = Path(out) / "failures/failure_matrix.csv"
    if not path.exists():
        return
    with path.open() as stream:
        matrix = list(csv.DictReader(stream))
    for row in matrix:
        row["all_failed"] = int(int(row["completed_groups"]) == len(groups) and
                                all(row[f"{label}_failed"] == "1" for label, _, _ in groups))
    paired.atomic_csv(path, matrix)


def export_extra(out, journal, groups):
    summaries = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else []
    for summary in summaries:
        label = summary["configuration"]
        records = []
        for row in journal.rows():
            if row["configuration"] != label:
                continue
            path = out / "telemetry" / label / f"{int(row['scenario'])}.jsonl"
            if path.exists():
                records.extend(json.loads(line) for line in path.read_text().splitlines())
        if not records:
            continue
        values = [r["planning_ms"] for r in records]
        summary.update(planning_p50_ms=float(np.percentile(values, 50)),
                       planning_p95_ms=float(np.percentile(values, 95)),
                       planning_p99_ms=float(np.percentile(values, 99)),
                       recorded_control_steps=len(records))
        checked = [r for r in records if r["shadow_checked"]]
        summary["shadow_checked_steps"] = len(checked)
        summary["action_change_rate_vs_original"] = float(np.mean(
            [r["changed_vs_original"] for r in checked])) if checked else None
        checked_active = [r for r in checked if r["native_search_active"]]
        summary["shadow_checked_active_steps"] = len(checked_active)
        summary["action_change_rate_vs_original_when_active"] = float(np.mean(
            [r["changed_vs_original"] for r in checked_active])) if checked_active else None
        summary["action_change_rate_vs_sac"] = float(np.mean([r["changed_vs_sac"] for r in records]))
        summary["mean_shadow_audit_ms"] = float(np.mean([r["shadow_ms"] for r in records]))
        summary["mean_planning_including_shadow_ms"] = float(np.mean(
            [r["planning_ms"] + r["shadow_ms"] for r in records]))
        active = [r for r in records if r["native_search_active"]]
        summary["wm_elite_active_steps"] = len(active)
        summary["wm_evaluated_candidate_total"] = int(sum(r["wm_candidates"] for r in records))
        for name in ("wm_weight_l1", "wm_mean_update_l2", "wm_std_update_l2", "wm_score_std",
                     "wm_joint_applied", "wm_fallback", "wm_rollout_ms"):
            summary[f"{name}_when_active"] = float(np.mean([r[name] for r in active])) if active else None
    paired.atomic_json(out / "summary.json", summaries)
    paired.atomic_csv(out / "summary.csv", summaries)
    if journal.rows():
        pairs = [(groups[0][0], label) for label, _, _ in groups[1:]]
        for full_label, weight, terminal in groups:
            if terminal:
                pairs.extend((label, full_label) for label, other_weight, other_terminal in groups
                             if not other_terminal and other_weight == weight)
        paired.atomic_csv(out / "paired_comparisons.csv", paired_comparisons(
            journal.rows(), samples=2000, seed=20261124,
            pairs=pairs))
    failures = []
    baseline = {r["scenario"]: r for r in journal.rows() if r["configuration"] == groups[0][0]}
    for row in journal.rows():
        if row["final_success"] >= .5:
            continue
        base = baseline.get(row["scenario"])
        failures.append({key: row.get(key) for key in ("configuration", "scenario", "native_success",
            "final_success", "episode_crash", "episode_out_of_road", "end_reason", "final_route_completion")} |
            {"baseline_strict_success": None if base is None else base["final_success"],
             "regressed_vs_control": None if base is None else int(base["final_success"] >= .5)})
    paired.atomic_csv(out / "failure_analysis.csv", failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--weights", nargs="+", type=float, default=[.25, .5, 1.])
    parser.add_argument("--full-return-weight", type=float, default=.5)
    parser.add_argument("--no-full-return", action="store_true")
    parser.add_argument("--shadow-every", type=int, default=20, help="Same-state physical-only audit cadence; 0 disables")
    parser.add_argument("--split", choices=["regression", "development"], default="regression")
    parser.add_argument("--smoke-steps", type=int, default=0)
    parser.add_argument("--smoke-scenes", type=int, default=2)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.shadow_every < 0 or args.smoke_steps < 0 or args.smoke_scenes <= 0:
        parser.error("Invalid shadow/smoke budget")
    groups = group_definitions(args.weights, None if args.no_full_return else args.full_return_weight)
    out = args.output_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / ".runner.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    release = json.loads((ROOT / "models/manifest.json").read_text())
    checkpoint = ROOT / release["checkpoint"]
    if digest(checkpoint) != release["checkpoint_sha256"]:
        raise ValueError("Retained WM200k+RL300k checkpoint checksum changed")
    profile_path = ROOT / release["profile"]
    raw = OmegaConf.load(profile_path)
    if (raw.mpr_mpc.mppi.num_samples, raw.mpr_mpc.mppi.num_elites, raw.mpr_mpc.mppi.iterations,
            raw.mpr_mpc.mppi.tracking.prediction_steps) != (64, 8, 4, 5):
        raise ValueError("The frozen sampling and physical prediction budget changed")
    if raw.mpr_mpc.mppi.tracking.optimize_throttle:
        raise ValueError("This experiment must retain steering-only optimization")
    options_path = ROOT / "wm_elite_mppi/config.yaml"
    options = OmegaConf.load(options_path)
    selected_payload = json.loads((ROOT / release["scenarios"]).read_text())
    selected = selected_payload["scenarios"] if isinstance(selected_payload, dict) else selected_payload
    if len(selected) != 100 or len(set(selected)) != 100:
        raise ValueError("Expected original fixed100 scenarios")
    if args.split == "regression":
        all_scenes = selected
        reference_dir = ROOT / "reports/selected_run/initial_states"
    else:
        all_scenes = json.loads((ROOT / "wm_elite_mppi/development_scenarios.json").read_text())["scenarios"]
        if set(all_scenes) & set(selected) or any(10000 <= s < 12000 for s in all_scenes):
            raise ValueError("Development maps overlap retained test/training maps")
        reference_dir = out / "initial_states"
    scenarios = all_scenes[:args.smoke_scenes] if args.smoke_steps else all_scenes
    seed = int(release["test_seed"])
    code_files = [Path(__file__), ROOT / "wm_elite_mppi/local_mppi.py", ROOT / "wm_elite_mppi/scoring.py",
                  ROOT / "planning/local_mppi.py", ROOT / "planning/tracking_evaluator.py", ROOT / "planning/coordinator.py"]
    expected = dict(protocol="wm_elite_physical_top8_v1", checkpoint_sha256=digest(checkpoint),
        profile_sha256=digest(profile_path), options_sha256=digest(options_path), seed=seed,
        split=args.split, scenarios=scenarios, groups=[list(g) for g in groups],
        smoke_steps=args.smoke_steps, shadow_every=args.shadow_every,
        code_sha256={str(p.relative_to(ROOT)): digest(p) for p in code_files})
    manifest = out / "manifest.json"
    if manifest.exists():
        if not args.resume:
            raise FileExistsError("Use --resume or a fresh directory")
        prior = json.loads(manifest.read_text())
        if any(prior.get(key) != value for key, value in expected.items()):
            raise ValueError("Resume code/model/config/scenario protocol changed")
    else:
        if (out / "episodes.csv").exists():
            raise FileExistsError("Refusing to overwrite older results")
        paired.atomic_json(manifest, expected | dict(checkpoint=str(checkpoint),
            code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip(),
            environment=OmegaConf.to_container(raw.metadrive, resolve=True)))
    raw.checkpoint = str(checkpoint)
    raw.seed = seed
    raw.work_dir = str(out)
    raw.log_root = str(ROOT / "logs")
    raw.benchmark.output_dir = str(out)
    raw.benchmark.collision_as_failure = raw.benchmark.paired_episode_seeds = True
    raw.benchmark.mppi_eval_seed = seed
    raw.benchmark.save_step_diagnostics = True
    raw.enable_wandb = raw.save_agent = raw.save_video = False
    OmegaConf.save(raw, out / "config.yaml")
    paired.atomic_json(out / "scenarios.json", dict(scenarios=scenarios))
    print(f"Checkpoint: {checkpoint}\nOutput: {out}\nSplit: {args.split}; maps={len(scenarios)}; "
          f"groups={len(groups)}; total episodes={len(scenarios) * len(groups)}", flush=True)
    print("Groups:", groups, "\nStrict success = arrival AND no collision", flush=True)
    if args.prepare_only:
        return
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    references = {int(p.stem): json.loads(p.read_text())["hashes"] for p in reference_dir.glob("*.json")}
    observed = {}
    original_cfg, original_env, original_agent = suite._make_cfg, suite.make_env, suite._make_agent
    def fixed_cfg(*a, **kw):
        return paired.preserve_scenario_range(*original_cfg(*a, **kw), all_scenes)
    suite._make_cfg = fixed_cfg
    _, cfg = fixed_cfg(raw, release["version"], checkpoint, scenarios)
    set_seed(seed)
    env = paired.make_paired_env(cfg, out, "preflight", references, observed, factory=original_env)
    try:
        for index, scene in enumerate(scenarios, 1):
            set_seed((seed + scene) % 2**32)
            env.reset(seed=scene)
            if index == 1 or index % 10 == 0 or index == len(scenarios):
                print(f"[paired reset {index}/{len(scenarios)}] scene={scene} OK", flush=True)
    finally:
        env.close()
    # Reuse journals and failure exporters; variant changes are process-local.
    paired.VARIANTS = tuple((label, "full_mpr_mpc") for label, _, _ in groups)
    original_failure_export = paired.export_failures
    paired.export_failures = lambda directory, rows: export_group_failures(
        original_failure_export, directory, rows, groups)
    journal = paired.EpisodeJournal(out, scenarios, seed)
    for (label, scene), record in journal.records.items():
        if record["initial_hashes"] != references[scene]:
            raise ValueError(f"Saved episode pairing changed: {label}/{scene}")
    active = {"label": None, "wm_cfg": None}
    streams = {}
    def factory(cfg):
        env = paired.make_paired_env(cfg, out, active["label"], references, observed, factory=original_env)
        if args.smoke_steps:
            native_step, native_reset = env.step, env.reset
            count = [0]
            def reset(**kw):
                count[0] = 0
                return native_reset(**kw)
            def step(action):
                obs, reward, done, info = native_step(action)
                count[0] += 1
                if count[0] >= args.smoke_steps and not done:
                    done, info = True, dict(info, end_reason="technical_smoke_cutoff")
                return obs, reward, done, info
            env.reset, env.step = reset, step
        return env
    suite.make_env = factory
    suite._make_agent = install_experimental_agent(original_agent, active, args.shadow_every)
    def on_step(scene, step, env, plan, done):
        key = active["label"], scene
        if step == 1:
            directory = out / "telemetry" / active["label"]
            directory.mkdir(parents=True, exist_ok=True)
            streams[key] = (directory / f"{scene}.jsonl").open("w")
        m = plan.metrics
        record = dict(scenario=scene, step=step, planning_ms=m["mpr/total_planning_ms"],
            shadow_ms=m.get("mppi/wm_shadow_ms", 0.), shadow_checked=m.get("mppi/wm_shadow_checked", 0.),
            changed_vs_original=m.get("mppi/wm_action_changed_vs_original"),
            changed_vs_sac=m.get("mppi/wm_action_changed_vs_sac", 0.),
            native_search_active=m.get("mppi/native_search_active", 0.),
            wm_candidates=m.get("mppi/wm_elite_candidates", 0.),
            wm_weight_l1=m.get("mppi/wm_elite_weight_l1", 0.),
            wm_mean_update_l2=m.get("mppi/wm_elite_mean_update_l2", 0.),
            wm_std_update_l2=m.get("mppi/wm_elite_std_update_l2", 0.),
            wm_score_std=m.get("mppi/wm_elite_score_std", 0.),
            wm_joint_applied=m.get("mppi/wm_elite_applied", 0.),
            wm_fallback=m.get("mppi/wm_elite_fallback", 0.),
            wm_rollout_ms=m.get("mppi/wm_elite_rollout_ms", 0.))
        streams[key].write(json.dumps(record, allow_nan=False) + "\n")
        if done:
            streams.pop(key).close()
    try:
        for label, weight, terminal in groups:
            pending = journal.pending(label)
            print(f"\n=== {label}: remaining {len(pending)}/{len(scenarios)} ===", flush=True)
            if not pending:
                continue
            active["label"] = label
            active["wm_cfg"] = OmegaConf.to_container(options.wm_elite, resolve=True)
            active["wm_cfg"].update(weight=weight, include_terminal_q=terminal)
            variant = OmegaConf.create(OmegaConf.to_container(raw, resolve=True))
            variant.evaluation_stack = "full_mpr_mpc"
            variant.benchmark.output_dir = str(out / "groups" / label)
            variant.wm_elite = active["wm_cfg"]
            OmegaConf.save(variant, out / f"config_{label}.yaml")
            def save_episode(row):
                row.update(configuration=label, test_seed=seed, wm_weight=weight,
                    wm_terminal_q=terminal, technical_smoke=bool(args.smoke_steps),
                    episode=all_scenes.index(int(row["scenario"])) + 1,
                    traffic_seed=(int(row["scenario"]) * 1009 + seed) % 2**32)
                for key, value in list(row.items()):
                    if key.startswith("mean_mppi_wm_"):
                        row[key.removeprefix("mean_")] = value
                journal.save(row, observed[int(row["scenario"])])
                journal.export()
                print(f"[saved {len(journal.records)}/{len(groups) * len(scenarios)}] {label} "
                      f"scene={row['scenario']} success={row['final_success']:.0f} "
                      f"crash={row['episode_crash']:.0f} OOR={row['episode_out_of_road']:.0f}", flush=True)
            suite._evaluate_checkpoint(variant, release["version"], checkpoint, pending,
                                       on_episode=save_episode, on_step=on_step)
            journal.export(summary=True)
            export_extra(out, journal, groups)
    finally:
        for stream in streams.values():
            stream.close()
        suite._make_cfg, suite.make_env, suite._make_agent = original_cfg, original_env, original_agent
        journal.export(summary=True)
        export_extra(out, journal, groups)
    print(f"Summary: {out / 'summary.csv'}\nFailures: {out / 'failures/all_failed_seeds.json'}", flush=True)


if __name__ == "__main__":
    main()
