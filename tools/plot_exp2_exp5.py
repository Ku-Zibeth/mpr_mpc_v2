"""Draw supplementary Exp2/Exp5 figures from saved MetaDrive measurements."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import logging
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from Experiments.plotting.road_renderer import actor_patch, road

A = "A_lattice_sac"
B = "B_mpr_mpc_retained_hybrid"
METHODS = (A, B)
COLORS = {A: "#236392", B: "#BD572B"}
LABELS = {A: "A  Lattice + SAC", B: "B  Hybrid MPPI"}
PRED = "#267C6F"
GRAY = "#515963"
KINDS = ("gain", "noise", "delay")
AXES = {
    "gain": ("Steering gain loss", "Gain loss (%)", [0, 5, 10, 20], 100),
    "noise": ("Gaussian steering noise", "Noise standard deviation", [0, .02, .05, .1], 1),
    "delay": ("Steering actuation delay", "Delay (ms)", [0, 100, 200, 300], 100),
}


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def steps(path):
    with gzip.open(path, "rt") as stream:
        return [json.loads(line) for line in stream]


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=300)
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)
    print(name, flush=True)


def key(row):
    return row["method"], row["condition"], float(row["severity"])


def values(rows, field):
    return np.asarray([row.get(field) for row in rows], dtype=float)


def actual_xy(rows):
    return np.vstack(([rows[0]["pre"]["x"], rows[0]["pre"]["y"]],
                      np.column_stack((values(rows, "ego_x"), values(rows, "ego_y")))))


def frame(ax, xyz, margin):
    lo, hi = xyz.min(axis=0) - margin, xyz.max(axis=0) + margin
    ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]))


def series(ax, rows, field, method, **kw):
    return ax.plot(values(rows, "post_time"), values(rows, field),
                   color=COLORS[method], label=LABELS[method], **kw)


def fixed_case(run, out, manifest):
    cases = run / "exp2/fixed_reference_pairs"
    for scene in manifest["scenarios"][:manifest["protocol"]["fixed_reference"]["map_count"]]:
        for origin in manifest["protocol"]["fixed_reference"]["origin_steps"]:
            folder = cases / f"{scene}_{origin}"
            if not (folder / "pair.json").is_file():
                continue
            hybrid = steps(folder / f"{B}.jsonl.gz")
            if hybrid[0]["mppi_first_action_changed"]:
                break
        else:
            continue
        break
    else:
        raise ValueError("No fixed-reference origin with a first-step MPPI intervention")

    pair = json.loads((folder / "pair.json").read_text())
    traces = {A: steps(folder / f"{A}.jsonl.gz"), B: hybrid}
    positions = {method: actual_xy(rows) for method, rows in traces.items()}
    dt = manifest["protocol"]["control_dt"]
    forecast = np.asarray(hybrid[0]["mppi_prediction_trajectory"])
    if not np.allclose(forecast[0], positions[B][0], atol=1e-4, rtol=0):
        raise ValueError("Unexpected forecast frame or time origin")
    if len(forecast) != 1 + manifest["protocol"]["fixed_reference"]["primary_steps"]:
        raise ValueError("Unexpected forecast horizon")
    ref = pair["fixed_reference"]
    t = np.asarray(ref["t"])
    ref_xy = np.column_stack([np.interp(np.arange(11)*dt, t, coord)
                              for coord in np.asarray(ref["xy"]).T])

    fig = plt.figure(figsize=(12.0, 6.7), layout="constrained")
    gs = fig.add_gridspec(3, 2, width_ratios=(1.25, 1))
    ax = fig.add_subplot(gs[:, 0])
    geom = json.loads((folder / f"{A}_road.json").read_text())
    road(ax, geom)
    for actor in pair["checks"][A]["initial_actors"]:
        if actor["kind"] == "vehicle":
            actor_patch(ax, actor, color="#808692", alpha=.4)
    actor_patch(ax, traces[A][0]["pre"], color="#6B7480", alpha=.16)
    ax.plot(*ref_xy.T, "--", color=GRAY, label="Frozen SAC reference", zorder=3)
    ax.plot(*forecast.T, "D:", color=PRED, ms=3.6, label="B first physical rollout (0.5 s)", zorder=5)
    for method in METHODS:
        pts = positions[method]
        ax.plot(*pts.T, ".-", color=COLORS[method], label=f"{method[0]} measured", zorder=4)
        ax.scatter(*pts[-1], s=34, c=COLORS[method], zorder=6, marker="s")
    ax.scatter(*positions[A][0], s=45, color="#25292D", zorder=7, marker="o")
    frame(ax, np.vstack([ref_xy, forecast, *positions.values()]), 2.7)
    ax.set_title("(a) Common reference, forecast and measured poses", loc="left")
    ax.legend(loc="best", fontsize=8)

    ax = fig.add_subplot(gs[0, 1])
    for method, rows in traces.items():
        times = np.r_[values(rows, "pre_time"), rows[-1]["post_time"]]
        u = values(rows, "applied_steering")
        ax.step(times, np.r_[u, u[-1]], where="post", color=COLORS[method], label=LABELS[method])
    u = values(hybrid, "nominal_steering")
    ax.step(times, np.r_[u, u[-1]], where="post", color=GRAY, ls="--", label="B before MPPI")
    ax.axvspan(0, dt, color=PRED, alpha=.10)
    delta = hybrid[0]["applied_steering"] - hybrid[0]["nominal_steering"]
    ax.set(title=f"(b) Executed steering | first correction {delta:+.3f}", ylabel="Normalized steer")
    ax.legend(loc="best", fontsize=8)

    ax = fig.add_subplot(gs[1, 1])
    for method, rows in traces.items():
        series(ax, rows, "actual_lateral_tracking_error", method, marker=".", ms=3)
    ax.axhline(0, color=GRAY, lw=.7)
    ax.set(title="(c) Signed lateral error to the common reference", ylabel="Lateral error (m)")

    ax = fig.add_subplot(gs[2, 1])
    for method, rows in traces.items():
        series(ax, rows, "planning_execution_risk_gap", method, marker=".", ms=3)
    ax.axhline(0, color=GRAY, lw=.7)
    ax.set(title="(d) Measured geometry risk: execution minus reference",
           ylabel="Risk gap (unitless)", xlabel="Time from common origin (s)")
    fig.suptitle(f"Experiment 2 | Fixed-reference execution on scene {scene}, step {origin}", weight="bold")
    save(fig, out, "01_fixed_reference_case")
    mismatch = float(np.linalg.norm(positions[B][1]-forecast[1]))
    return {"scene": scene, "origin_step": origin, "first_steering_correction": delta,
            "first_step_physical_prediction_error_m": mismatch,
            "selection": "First registered scene and origin with a step-1 intervention, independent of improvement"}


def fixed_effects(run, out):
    rows = json.loads((run / "exp2/fixed_reference_statistics.json").read_text())
    panels = [
        ("lateral_error_rms", "Lateral RMSE", "mm", 1000),
        ("heading_error_rms", "Heading RMSE", "deg", 1),
        ("body_clearance_minimum", "Minimum body clearance", "mm", 1000),
        ("road_clearance_minimum", "Minimum road clearance", "mm", 1000),
        ("mean_planning_execution_risk_gap", "Mean execution risk gap", "unitless", 1),
        ("lateral_jerk_rms", "Lateral jerk RMS", "m/s³", 1),
    ]
    fig, grid = plt.subplots(2, 3, figsize=(11.0, 5.0), layout="constrained")
    for ax, (metric, title, unit, scale) in zip(grid.flat, panels):
        ax.axvline(0, color=GRAY, ls="--", lw=.9)
        for yi, row in enumerate(rows):
            field = "common_" + metric
            point, low, high = [scale*row[field+suffix] for suffix in ("", "_ci95_low", "_ci95_high")]
            ax.hlines(yi, low, high, lw=2.3, color=COLORS[B])
            ax.scatter(point, yi, s=45, c=COLORS[B], zorder=3)
        ax.set(yticks=range(len(rows)), yticklabels=[f'{r["window_steps"]*0.1:.1f} s' for r in rows],
               ylim=(len(rows)-.4, -.6), title=title, xlabel=f"B − A ({unit})")
    n = rows[0]["paired_origins"]
    maps = rows[0]["unique_maps"]
    fig.suptitle(f"Experiment 2 | Paired execution effects over {n} origins in {maps} maps\n"
                 "Point estimates and map-cluster bootstrap 95% intervals", weight="bold")
    save(fig, out, "02_fixed_reference_effects")


def nominal(out, summary, paired):
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.0), layout="constrained")
    baseline = [summary[method, "nominal", 0] for method in METHODS]
    for index, (method, row) in enumerate(zip(METHODS, baseline)):
        style = dict(color=COLORS[method], label=LABELS[method], width=.34)
        d = (index-.5)*.36
        bars = axes[0].bar(np.arange(3)+d, [100*row[x] for x in ("success", "crash", "out_of_road")], **style)
        axes[0].bar_label(bars, fmt="%.0f%%", padding=3, fontsize=8)
        bars = axes[2].bar(np.arange(2)+d, [row[f"total_planning_p{p}_ms"] for p in (50, 95)], **style)
        axes[2].bar_label(bars, fmt="%.0f", padding=3, fontsize=8)
    axes[0].set(xticks=range(3), xticklabels=["Strict\nsuccess", "Collision", "Out of\nroad"],
                ylabel="Episodes (%)", ylim=(0, 105), title="(a) Full-episode outcomes")
    axes[0].legend(fontsize=8, loc="upper right")
    changes = paired["nominal", 0]["mcnemar_by_repeat"][0]
    labels = ["Both succeed", "B succeeds only", "A succeeds only", "Both fail"]
    counts = [changes[field] for field in ("both_success", "rescued", "induced", "both_failure")]
    bars = axes[1].barh(labels, counts, color=["#A7B0B8", COLORS[B], COLORS[A], "#606A75"])
    axes[1].bar_label(bars, padding=4)
    axes[1].set(xlabel="Paired scenarios", xlim=(0, 92), title="(b) Same-map outcome changes")
    axes[1].invert_yaxis()
    axes[2].axhline(100, color=GRAY, ls="--", lw=1, label="100 ms control period")
    axes[2].set(xticks=[0, 1], xticklabels=["P50", "P95"], ylabel="Planning wall time (ms)",
                ylim=(0, 232), title="(c) Planning latency")
    axes[2].legend(handles=[Line2D([], [], color=GRAY, ls="--", label="100 ms control period")],
                   loc="upper left", fontsize=8)
    fig.suptitle("Experiment 2 | Full closed loop on 100 paired scenarios", weight="bold")
    save(fig, out, "03_nominal_ab_outcomes")


def robustness(out, summary, paired, gain):
    fig, grid = plt.subplots(3, 3, figsize=(11.3, 8.0), layout="constrained")
    for col, kind in enumerate(KINDS):
        title, xlabel, ticks, scale = AXES[kind]
        for row, (metric, label, ylim) in enumerate([
            ("success", "Strict success (%)", (42, 102)),
            ("out_of_road", "Out of road (%)", (-1, 46)),
            ("crash", "Collision (%)", (-1, 29)),
        ]):
            ax = grid[row, col]
            for method in METHODS:
                records = [summary[method, "nominal", 0], *(s for k, s in sorted(summary.items())
                           if k[:2] == (method, kind))]
                x = [s["severity"]*scale for s in records]
                color = COLORS[method]
                ax.plot(x, 100*values(records, metric), "o-", color=color, ms=4, label=LABELS[method])
                ax.fill_between(x, 100*values(records, metric+"_ci95_low"),
                                100*values(records, metric+"_ci95_high"), color=color, alpha=.12)
            ax.set(xticks=ticks, ylim=ylim)
            if row == 0:
                ax.set_title(title, weight="bold")
            if row == 2:
                ax.set_xlabel(xlabel)
            if col == 0:
                ax.set_ylabel(label)
    grid[0,0].legend(loc="lower left", fontsize=8)
    fig.suptitle("Experiment 5 | Steering perturbations across 100 paired scenarios per setting\n"
                 "Shading shows scene-cluster bootstrap 95% intervals by method", weight="bold")
    save(fig, out, "04_robustness_curves")

    fig, grid = plt.subplots(2, 3, figsize=(11.3, 5.8), sharey="row", layout="constrained")
    for col, kind in enumerate(KINDS):
        title, xlabel, ticks, scale = AXES[kind]
        for row, (source, metric, factor, color) in enumerate([
            (paired, "success", 100, COLORS[B]), (gain, "robustness_gain_pp", 1, PRED)
        ]):
            ax = grid[row,col]
            ax.axhline(0, color=GRAY, ls="--", lw=1)
            selected = sorted([r for (k, _), r in source.items() if k == kind], key=lambda r: r["severity"])
            if row == 0:
                selected.insert(0, paired["nominal",0])
            x = scale*values(selected, "severity")
            y, low, high = [factor*values(selected, metric+s) for s in ("", "_ci95_low", "_ci95_high")]
            ax.vlines(x, low, high, color=color, lw=1.5)
            ax.plot(x, y, "o-", color=color, ms=4)
            if row == 0:
                ax.set_title(title, weight="bold")
            else:
                ax.set_xlabel(xlabel)
            ax.set_xticks(ticks if row == 0 else ticks[1:])
            if col == 0:
                ax.set_ylabel("Success B − A (pp)" if row == 0 else "B − A in change from\nown nominal (pp)")
            if kind == "delay":
                ax.annotate(f"{y[-1]:+.0f} pp", (x[-1], y[-1]), xytext=(-8, 7), textcoords="offset points",
                            ha="right", fontsize=9, color=color)
    fig.suptitle("Experiment 5 | Paired success and robustness effects\n"
                 "Above zero favors B; map-cluster bootstrap 95% intervals", weight="bold")
    save(fig, out, "05_paired_robustness_effects")


def delay_case(run, out, manifest):
    rows = read_csv(run / "exp5/episodes.csv")
    index = {(int(r["scenario"]), *key(r)): r for r in rows}
    chosen = next(scene for scene in manifest["scenarios"]
                  if float(index[scene,A,"delay",3]["final_success"])
                  and float(index[scene,B,"nominal",0]["final_success"])
                  and float(index[scene,B,"delay",3]["episode_out_of_road"]))
    episodes = {method: index[chosen,method,"delay",3] for method in METHODS}
    traces = {method: steps(run / row["telemetry_path"]) for method, row in episodes.items()}
    failure = next(row for row in traces[B] if row["out_of_road"])
    window = (max(0, failure["post_time"]-3), failure["post_time"])
    fig, grid = plt.subplots(1, 3, figsize=(12.6, 4.4), layout="constrained")
    ax = grid[0]
    for method in METHODS:
        series(ax, traces[method], "route_completion", method)
    ax.axvline(window[1], color=GRAY, ls="--", lw=.8)
    ax.set(xlabel="Simulation time (s)", ylabel="Route completion (fraction)",
           ylim=(0, 1.05), title="(a) Closed-loop route progress")
    ax.legend(fontsize=8, loc="lower right")

    ax = grid[1]
    road(ax, json.loads((run / episodes[A]["road_geometry_path"]).read_text()))
    for method in METHODS:
        ax.plot(*actual_xy(traces[method]).T, color=COLORS[method])
    stop = np.array([failure["ego_x"],failure["ego_y"]])
    ax.scatter(*stop, color=COLORS[B], marker="X", s=55, zorder=5, label="B exits road")
    frame(ax, np.vstack([stop, actual_xy(traces[B])[-min(12, len(traces[B])+1)]]), 4)
    ax.legend(fontsize=8)
    ax.set_title("(b) Measured trajectories at the exit")

    ax = grid[2]
    b = traces[B]
    commanded = values(b, "selected_steering")
    applied = values(b, "applied_steering")
    if len(b) <= 3 or not np.allclose(applied[3:], commanded[:-3], atol=1e-6, rtol=0):
        raise ValueError("Saved steering commands do not match the three-step FIFO delay")
    time = np.r_[values(b, "pre_time"), b[-1]["post_time"]]
    ax.step(time, np.r_[commanded, commanded[-1]], where="post", color=GRAY, ls="--", label="B planned command")
    ax.step(time, np.r_[applied, applied[-1]], where="post", color=COLORS[B], label="B applied after delay")
    ax.axvline(window[1], color=GRAY, ls=":", lw=.8)
    ax.set(xlim=window, xlabel="Simulation time (s)", ylabel="Normalized steering",
           title="(c) Commands in the 3 s before the exit")
    ax.legend(fontsize=8)
    fig.suptitle(f"Experiment 5 | 300 ms steering delay, scene {chosen} (illustrative failure)", weight="bold")
    save(fig, out, "06_delay_failure_case")
    return {"scene": chosen, "first_out_of_road_s": failure["post_time"],
            "selection": "First registered map with A delay success, B nominal success and B delay out of road"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    out = args.output or run / "publication_figures"
    manifest = json.loads((run / "manifest.json").read_text())
    summary = {key(r): r for r in json.loads((run / "exp5/summary.json").read_text())}
    if len(summary) != 20 or any(r["episodes"] != 100 for r in summary.values()):
        raise ValueError("Expected the completed experiment with 100 episodes in every method/setting")
    sources = {name: {(r["condition"], r["severity"]): r for r in json.loads((run/"exp5"/name).read_text())}
               for name in ("paired_statistics.json", "robustness_gain.json")}
    out.mkdir(parents=True, exist_ok=True)
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 10,
        "axes.spines.right": False, "axes.spines.top": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.alpha": .16,
        "figure.facecolor": "white", "pdf.fonttype": 42, "lines.linewidth": 1.65,
        "legend.framealpha": .92,
    })
    fixed = fixed_case(run, out, manifest)
    fixed_effects(run, out)
    nominal(out, summary, sources["paired_statistics.json"])
    robustness(out, summary, sources["paired_statistics.json"], sources["robustness_gain.json"])
    delay = delay_case(run, out, manifest)
    metadata = {"source_run": str(run),
                "manifest_sha256": hashlib.sha256((run/"manifest.json").read_bytes()).hexdigest(),
                "fixed_reference_case": fixed, "delay_case": delay}
    (out/"figure_metadata.json").write_text(json.dumps(metadata, indent=2)+"\n")


if __name__ == "__main__":
    main()
