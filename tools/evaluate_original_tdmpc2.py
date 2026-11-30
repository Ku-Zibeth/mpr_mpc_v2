"""Original trained TD-MPC2 on the retained ABCD environment and fixed maps.

The original agent/runtime is imported explicitly; only the shared environment,
paired-reset evidence and reporting utilities come from this repository.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
DEFAULT_RUN = WORKSPACE / "logs/metadrive-risk/1/tdmpc2_metadrive_risk"
LABEL = "E_tdmpc2_original"


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def atomic_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def make_paired_env(cfg, out, reference, make_env, snapshot):
    """Same two-reset initialization and native traffic seeds as ABCD runner."""
    env = make_env(cfg)
    native = env.unwrapped_metadrive
    native.config["force_destroy"] = True
    reset_native = env.reset
    state = {"initialized": False, "scene": None}

    def reset(*, seed):
        state["scene"] = int(seed)
        if not state["initialized"]:
            reset_native(seed=seed)
            if not native.engine.global_config["force_destroy"]:
                raise RuntimeError("Native force_destroy reset is required")
            manager = native.engine.traffic_manager
            if manager.random_traffic:
                raise RuntimeError("Expected random_traffic=false, as in ABCD")
            traffic_reset = manager.reset

            def paired_traffic_reset(*args, **kwargs):
                manager.seed((state["scene"] * 1009 + int(cfg.seed)) % 2**32)
                return traffic_reset(*args, **kwargs)

            manager.reset = paired_traffic_reset
            state["initialized"] = True
        obs = reset_native(seed=seed)
        if int(native.current_seed) != int(seed):
            raise RuntimeError(f"Scenario remapped: {seed}")
        actual = snapshot(env, obs)
        expected = json.loads((reference / "initial_states" / f"{seed}.json").read_text())
        different = [key for key, value in expected["hashes"].items()
                     if actual["hashes"].get(key) != value]
        atomic_json(out / "initial_states" / f"{seed}.json", actual)
        if different:
            atomic_json(out / "pairing_mismatches" / f"{seed}.json",
                        dict(expected=expected, actual=actual, different_components=different))
            raise RuntimeError(f"Initial state differs from ABCD: scene={seed}, {different}")
        return obs

    env.reset = reset
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_RUN / "models/final.pt")
    parser.add_argument("--training-config", type=Path, default=DEFAULT_RUN /
                        "wandb/run-20260831_215832-sazw0gtp/files/config.yaml")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--smoke-steps", type=int, default=0)
    args = parser.parse_args()
    if args.smoke_steps < 0:
        parser.error("smoke-steps must be nonnegative")

    # Do not import evaluate_model_suite/_bootstrap: those select MPR's runtime.
    original_runtime = WORKSPACE / "tdmpc2"
    sys.path[:0] = [str(original_runtime), str(ROOT), str(WORKSPACE)]
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from common.parser import cfg_to_dataclass
    from common.seed import set_seed
    from env import make_env
    from evaluation_pairing import snapshot
    from evaluation_success import apply_collision_failure
    from evaluation_statistics import summarize_runs, paired_comparisons
    from tdmpc2 import TDMPC2
    import inspect

    agent_source = Path(inspect.getfile(TDMPC2)).resolve()
    if agent_source != (original_runtime / "tdmpc2.py").resolve():
        raise RuntimeError(f"Wrong TD-MPC2 runtime: {agent_source}")
    out = args.output_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / ".runner.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    checkpoint = args.checkpoint.expanduser().resolve()
    training_config = args.training_config.expanduser().resolve()
    release = json.loads((ROOT / "models/manifest.json").read_text())
    reference = ROOT / "reports/selected_run"
    profile_path = ROOT / release["profile"]
    profile = OmegaConf.load(profile_path)
    payload = json.loads((ROOT / release["scenarios"]).read_text())
    all_scenes = payload["scenarios"] if isinstance(payload, dict) else payload
    if len(all_scenes) != 100 or len(set(all_scenes)) != 100:
        raise ValueError("Require the exact 100 unique ABCD scenarios")
    scenarios = all_scenes[:3] if args.smoke_steps else all_scenes
    saved = OmegaConf.to_container(OmegaConf.load(training_config), resolve=True)
    raw = {key: value["value"] for key, value in saved.items()
           if isinstance(value, dict) and "value" in value}
    raw.update(seed=int(release["test_seed"]), eval_episodes=len(scenarios),
               compile=False, enable_wandb=False, save_agent=False, save_video=False,
               work_dir=str(out), checkpoint=str(checkpoint),
               algorithm_version=str(profile.algorithm_version),
               metadrive=OmegaConf.to_container(profile.metadrive, resolve=True),
               mpc=True, planner={"type": "mppi", "final_cost_lambda": 0.0},
               flow={"enabled": False}, residual_rl={"enabled": False},
               mpr_mpc={"enabled": False}, self_improve={"enabled": False},
               cost={"enabled": False, "q_enabled": False})
    config = OmegaConf.create(raw)
    expected = dict(protocol="original_tdmpc2_selected100_v1", scenarios=scenarios,
                    seed=int(config.seed), smoke_steps=args.smoke_steps,
                    checkpoint_sha256=sha256(checkpoint),
                    training_config_sha256=sha256(training_config),
                    selected_profile_sha256=sha256(profile_path),
                    runtime_sha256=sha256(agent_source),
                    world_model_sha256=sha256(original_runtime / "common/world_model.py"),
                    runner_sha256=sha256(__file__),
                    success_definition="native arrival AND no collision throughout episode")
    manifest = out / "manifest.json"
    if manifest.exists():
        if not args.resume:
            raise FileExistsError("Use --resume or a fresh output directory")
        previous = json.loads(manifest.read_text())
        if any(previous.get(key) != value for key, value in expected.items()):
            raise ValueError("Resume protocol/model/config/code changed")
    else:
        if (out / "episodes.csv").exists():
            raise FileExistsError("Refusing to overwrite previous results")
        atomic_json(manifest, dict(expected, checkpoint=str(checkpoint),
                                  training_config=str(training_config), agent_source=str(agent_source),
                                  environment=OmegaConf.to_container(config.metadrive, resolve=True)))
    OmegaConf.save(config, out / "config.yaml")
    atomic_json(out / "scenarios.json", dict(scenarios=scenarios))
    print(f"Checkpoint: {checkpoint}\nOriginal runtime: {agent_source}\nResults: {out}", flush=True)
    print(f"Original planner: H={config.horizon}, samples={config.num_samples}, "
          f"elites={config.num_elites}, iterations={config.iterations}", flush=True)
    print("Same ABCD environment: density=0.075, accident_prob=0.8, road margin=0.1m; "
          "success=arrival AND no collision", flush=True)
    if args.prepare_only:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    cfg = cfg_to_dataclass(config)
    set_seed(cfg.seed)
    env = make_paired_env(cfg, out, reference, make_env, snapshot)
    rows = []
    for scene in scenarios:
        path = out / "completed" / f"{scene}.json"
        if path.exists():
            row = json.loads(path.read_text())
            if int(row["scenario"]) != scene or int(row["test_seed"]) != int(cfg.seed):
                raise ValueError(f"Invalid episode journal: {path}")
            rows.append(row)

    def export(final=False):
        ordered = sorted(rows, key=lambda row: scenarios.index(int(row["scenario"])))
        atomic_csv(out / "episodes.csv", ordered)
        failed = [row for row in ordered if row["final_success"] < 0.5]
        atomic_csv(out / "failures.csv", failed)
        atomic_json(out / "failed_scenarios.json", [row["scenario"] for row in failed])
        if not ordered:
            return
        summary = summarize_runs(LABEL, ordered, samples=2000, seed=20261124)
        summary.update(completed_episodes=len(rows), expected_episodes=len(scenarios),
                       complete=len(rows) == len(scenarios), technical_smoke=bool(args.smoke_steps))
        atomic_json(out / "summary.json", summary)
        atomic_csv(out / "summary.csv", [summary])
        if final and not args.smoke_steps:
            with (reference / "episodes.csv").open() as stream:
                old_rows = [{k: (None if v == "" else float(v) if _is_number(v) else v)
                             for k, v in row.items()}
                            for row in csv.DictReader(stream)]
            summaries = [summarize_runs(label, [r for r in old_rows if r["configuration"] == label],
                                       samples=2000, seed=20261124)
                         for label in dict.fromkeys(r["configuration"] for r in old_rows)]
            atomic_csv(out / "summary_all_five.csv", summaries + [summary])
            pairs = [(label, LABEL) for label in dict.fromkeys(r["configuration"] for r in old_rows)]
            atomic_csv(out / "paired_comparisons.csv", paired_comparisons(
                old_rows + ordered, samples=2000, seed=20261124, pairs=pairs))

    try:
        agent = TDMPC2(cfg)
        agent.load(str(checkpoint))
        agent.eval()
        discount = float(agent.discount)
        print(f"Loaded original model. gamma={discount}; no Lattice or residual SAC.", flush=True)
        for index, scene in enumerate(scenarios, 1):
            if any(int(row["scenario"]) == scene for row in rows):
                print(f"[{index:03d}/{len(scenarios)}] scene={scene} already saved; skip", flush=True)
                continue
            episode_seed = (int(cfg.seed) + scene) % 2**32
            set_seed(episode_seed)
            print(f"[{index:03d}/{len(scenarios)}] scene={scene} reset and compare ABCD hashes", flush=True)
            obs = env.reset(seed=scene)
            crashed = offroad = False
            total = discounted = cost = 0.0
            times, speeds, ttc = [], [], []
            first_crash = first_offroad = 0
            step = 0
            done = False
            (out / "steps").mkdir(exist_ok=True)
            with (out / "steps" / f"{scene}.jsonl").open("w") as stream:
                while not done:
                    started = time.perf_counter()
                    action = agent.act(obs, t0=step == 0, eval_mode=True)
                    planning_ms = (time.perf_counter() - started) * 1000
                    action_array = np.asarray(action, dtype=np.float32)
                    if action_array.shape != (2,) or not np.isfinite(action_array).all():
                        raise ValueError(f"Invalid original TD-MPC2 action: {action_array}")
                    obs, reward, done, info = env.step(action)
                    reward = float(reward)
                    if not np.isclose(reward, float(info["tdmpc2_reward"]), atol=1e-6):
                        raise ValueError("Reward definition mismatch")
                    discounted += discount**step * reward
                    step += 1
                    total += reward
                    cost += float(info.get("cost", 0))
                    contact = any(bool(info.get(key, False)) for key in
                                  ("crash", "crash_vehicle", "crash_object", "crash_building",
                                   "crash_human", "crash_sidewalk"))
                    outside = bool(info.get("out_of_road", False))
                    crashed |= contact
                    offroad |= outside
                    first_crash = first_crash or (step if contact else 0)
                    first_offroad = first_offroad or (step if outside else 0)
                    speed = float(env.unwrapped_metadrive.agent.speed)
                    speeds.append(speed)
                    times.append(planning_ms)
                    current_ttc = float(info.get("risk_field_min_ttc", float("nan")))
                    if np.isfinite(current_ttc) and current_ttc >= 0:
                        ttc.append(current_ttc)
                    stream.write(json.dumps(dict(scenario=scene, episode_step=step,
                        executed_action=action_array.tolist(), reward=reward,
                        cost=float(info.get("cost", 0)), speed_mps=speed,
                        route_completion=float(info.get("route_completion", 0)),
                        crash=contact, out_of_road=outside, planning_time_ms=planning_ms)) + "\n")
                    if step == 1 or step % 100 == 0:
                        stream.flush()
                        print(f"[progress] scene={scene} step={step} route={float(info.get('route_completion', 0)):.3f} "
                              f"speed={speed:.2f}m/s crash_any={int(crashed)}", flush=True)
                    if args.smoke_steps and step >= args.smoke_steps:
                        break
            row = dict(configuration=LABEL, version="tdmpc2_original", checkpoint=str(checkpoint),
                       episode=index, scenario=scene, test_seed=int(cfg.seed), episode_seed=episode_seed,
                       traffic_seed=(scene * 1009 + int(cfg.seed)) % 2**32,
                       length=step, end_reason=("technical_smoke_cutoff" if not done else str(info.get("end_reason", ""))),
                       episode_crash=float(crashed), episode_out_of_road=float(offroad),
                       final_success=float(info.get("success", 0)),
                       final_route_completion=float(info.get("route_completion", 0)),
                       collision_and_offroad=float(crashed and offroad),
                       first_crash_step=first_crash, first_out_of_road_step=first_offroad,
                       **{"return": total}, actual_discounted_return=discounted, sum_cost=cost,
                       mean_speed_mps=float(np.mean(speeds)), max_speed_mps=max(speeds),
                       mean_mpr_total_planning_ms=float(np.mean(times)),
                       planning_p50_ms=float(np.percentile(times, 50)),
                       planning_p95_ms=float(np.percentile(times, 95)),
                       mean_ttc=float(np.mean(ttc)) if ttc else None,
                       minimum_ttc=min(ttc) if ttc else None, ttc_valid_steps=len(ttc),
                       timeout=float(bool(info.get("truncated", False)) or bool(info.get("max_step", False))),
                       terminated=float(info.get("terminated", 0)), truncated=float(info.get("truncated", 0)),
                       technical_smoke=bool(args.smoke_steps))
            apply_collision_failure(row)
            atomic_json(out / "completed" / f"{scene}.json", row)
            rows.append(row)
            export()
            print(f"[saved {len(rows)}/{len(scenarios)}] scene={scene} native={row['native_success']:.0f} "
                  f"strict_success={row['final_success']:.0f} crash={int(crashed)} "
                  f"OOR={int(offroad)} route={row['final_route_completion']:.3f}", flush=True)
    finally:
        env.close()
        export(final=True)
    print(f"Finished. Summary: {out / 'summary.csv'}\nFailure seeds: {out / 'failed_scenarios.json'}", flush=True)


def _is_number(value):
    try:
        float(value)
        return True
    except (ValueError, TypeError):
        return False


if __name__ == "__main__":
    main()
