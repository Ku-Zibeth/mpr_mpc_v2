"""Compare each policy's own rolling 0.1 s plan with its measured next pose."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from plot_exp2_exp5 import A, B, actual_xy, steps
from plot_exp2_exp5_poster import BLUE, ORANGE, OUT, RUN, configure_poster_style, header, map_axis, scene_index

SCENE = 2099354
DETAIL_STEP = 160
WINDOW = (146, 175)
METHODS = (A, B)
COLORS = {A: BLUE, B: ORANGE}


def planned_xy(method, rows, dt):
    if method == A:
        if not all(np.isclose(r["reference_time"], dt) for r in rows):
            raise ValueError("Baseline reference points are not one control step ahead")
        return np.asarray([r["reference_pose"][:2] for r in rows])
    predictions = np.asarray([r["mppi_prediction_trajectory"] for r in rows])
    if predictions.shape != (len(rows), 6, 2) or not np.allclose(
        predictions[:, 0], actual_xy(rows)[:-1], atol=1e-4, rtol=0
    ):
        raise ValueError("Hybrid rollout should start at the measured pre-action pose")
    if not all(np.allclose(r["mppi_selected_sequence"][0], r["applied_action"], atol=1e-6)
               for r in rows):
        raise ValueError("Hybrid rollout must use the actual first action")
    return predictions[:, 1]


def draw(out, fonts):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.transforms import Affine2D

    configure_poster_style(fonts)
    manifest = json.loads((RUN / "manifest.json").read_text())
    dt = manifest["protocol"]["control_dt"]
    if not np.isclose(dt, .1):
        raise ValueError("Expected 0.1 s between plan and corresponding executed pose")
    episodes = scene_index(RUN / "exp2/episodes.csv", "method")
    if episodes[A, SCENE]["initial_hashes"] != episodes[B, SCENE]["initial_hashes"]:
        raise ValueError("Scenario initial-state hashes differ")
    traces = {m: steps(RUN / episodes[m, SCENE]["telemetry_path"]) for m in METHODS}
    actual = {m: actual_xy(trace) for m, trace in traces.items()}
    plan = {m: planned_xy(m, trace, dt) for m, trace in traces.items()}
    for method, trace in traces.items():
        if (len(trace) != int(episodes[method, SCENE]["length"]) or
                not trace[-1]["native_success"] or
                not np.allclose([r["post_time"]-r["pre_time"] for r in trace], dt)):
            raise ValueError("Expected a complete native episode with matched timestamps")
    if not np.allclose(actual[A][0], actual[B][0]):
        raise ValueError("Expected one common initial ego position")
    errors = {m: np.linalg.norm(plan[m]-actual[m][1:], axis=1)*100 for m in METHODS}
    k = DETAIL_STEP-1
    if not traces[B][k]["mppi_first_action_changed"]:
        raise ValueError("The selected step should show a hybrid MPPI correction")
    geometry = json.loads((RUN / episodes[A, SCENE]["road_geometry_path"]).read_text())

    fig = plt.figure(figsize=(12.4, 8.0), facecolor="white")
    header(fig, .96, .042, "实验二  ·  各自规划与实际执行的位置偏差")
    fig.text(.055, .876, f"场景 {SCENE}  |  同一初始场景，两种策略各自滚动规划并完整到达终点",
             fontsize=10, color="#314659")
    fig.text(.055, .844, "俯视图中的计划线由每步预测的 0.1 秒目标点依次连成。",
             fontsize=9.2, color="#405669")

    common_xy = np.vstack([actual[method] for method in METHODS])
    lo, hi = common_xy.min(axis=0)-9, common_xy.max(axis=0)+9
    for j, method in enumerate(METHODS):
        left = .06 + j*.458
        color = COLORS[method]
        pts = actual[method]
        ax = fig.add_axes([left, .474, .421, .318])
        map_axis(ax, geometry, Affine2D())
        ax.set(xlim=(lo[0],hi[0]), ylim=(lo[1],hi[1]))
        title = "A  Lattice + SAC" if method == A else "B  Lattice + SAC + 混合 MPPI"
        ax.set_title(title, loc="left", fontsize=11, color=color, pad=6)
        ax.plot(*pts.T, color=color, lw=1.8, zorder=3)
        ax.plot(*plan[method].T, color="#223448", ls=":", lw=1., zorder=4)
        ax.scatter(*pts[0], c="#19805A", s=30, ec="white", lw=.5, zorder=5)
        ax.scatter(*pts[-1], c="#233650", marker="*", s=68, ec="white", lw=.5, zorder=5)
        ax.scatter(*pts[k+1], c="#223448", ec="white", lw=.6, s=34, zorder=5)
        ax.annotate(f"第 {DETAIL_STEP} 步", pts[k+1], xytext=(5,-19), textcoords="offset points",
                    color="#314659", fontsize=8, arrowprops={"arrowstyle":"-","color":"#415C70","lw":.7})

        # The two symbols are the two positions at the same post-action time.
        inset = ax.inset_axes([.035, .045, .31, .40], zorder=7)
        p0, p1 = plan[method][k], pts[k+1]
        displacement = p1-p0
        angle = np.arctan2(displacement[1], displacement[0])
        endpoint = np.linalg.norm(displacement)*100
        local = Affine2D().translate(*(-p0)).rotate(-angle).scale(100)
        context = local.transform(pts[k:k+3])
        inset.plot(*context.T, color=color, lw=1., alpha=.58)
        inset.annotate("", (endpoint,0), (0,0),
                       arrowprops=dict(arrowstyle="<->", lw=1.2, color=color, shrinkA=0, shrinkB=0))
        inset.scatter(0,0, marker="D", s=18, c="#223448", zorder=5)
        inset.scatter(endpoint,0, s=22, c=color, zorder=5)
        inset.text(.50,.84,f"{errors[method][k]:.2f} cm", transform=inset.transAxes,
                   ha="center", va="center", weight="bold", fontsize=8.6, color=color,
                   bbox=dict(facecolor="#F3F7FB", edgecolor="none", pad=1), zorder=6)
        # Scale each zoom to its actual gap while keeping equal XY units.
        scale = max(endpoint, .15)
        inset.set(xlim=(-.46*scale,1.46*scale), ylim=(-.58*scale,.58*scale), xticks=[], yticks=[])
        inset.set_aspect("equal", adjustable="box")
        inset.patch.set(facecolor="#F3F7FB")
        for spine in inset.spines.values():
            spine.set(visible=True, edgecolor="#8EA9CA", linewidth=.8)
        inset.set_title(f"第 {DETAIL_STEP} 步 · 局部放大", fontsize=7.4, color="#314659", pad=4)
        inset.plot([-.35*scale,.15*scale], [-.44*scale,-.44*scale], color="#536477", lw=1.15)
        inset.text(-.1*scale,-.41*scale,f"{.5*scale:.2f} cm",ha="center",va="bottom",
                   fontsize=6.6,color="#536477", zorder=6)

    legend = [
        Line2D([], [], ls=":", color="#223448", marker="D", markersize=3, label="本组规划位置"),
        Line2D([], [], color="#5A7791", marker="o", markersize=3, label="本组实际执行位置"),
        Line2D([], [], ls="none", color="#19805A", marker="o", markersize=4, label="起点"),
        Line2D([], [], ls="none", color="#233650", marker="*", markersize=6, label="终点"),
    ]
    fig.legend(handles=legend, ncol=4, loc="center", bbox_to_anchor=(.5,.45),
               frameon=False, fontsize=8.6)

    ax = fig.add_axes([.085,.195,.575,.173])
    low, high = WINDOW
    x = np.arange(low,high+1)
    for method in METHODS:
        ax.plot(x, errors[method][x-1], color=COLORS[method], lw=1.75,
                label=("A" if method == A else "B"))
        ax.scatter(DETAIL_STEP, errors[method][k], c=COLORS[method], s=17, zorder=5)
    ax.axvline(DETAIL_STEP,color="#66798B",ls="--",lw=.75)
    ax.set(title=f"弯道局部（第 {low}–{high} 步）的计划–执行位置误差", xlim=(low,high),
           xlabel="控制步", ylabel="二维位置误差（cm）")
    ax.grid(alpha=.19)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=False, ncol=2, fontsize=8)

    tab_ax = fig.add_axes([.695,.173,.25,.215])
    tab_ax.axis("off")
    tab_ax.set_title("该场景的逐步位置误差", loc="left", fontsize=10)
    fields = [
        ("全程误差 RMSE", [np.sqrt(np.mean(errors[m]**2)) for m in METHODS]),
        ("全程误差 P95", [np.percentile(errors[m],95) for m in METHODS]),
        ("弯道局部误差 RMSE", [np.sqrt(np.mean(errors[m][x-1]**2)) for m in METHODS]),
    ]
    table = tab_ax.table(cellText=[[label, *(f"{value:.2f}" for value in vals)] for label, vals in fields],
                         colLabels=["指标（cm）", "A", "B"], loc="center", cellLoc="center",
                         colWidths=[.62,.19,.19], bbox=[0,.07,1,.86])
    table.auto_set_font_size(False)
    table.set_fontsize(8.6)
    for (row,col), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#E6EFF7" if row==0 else ("#F5F8FB" if row%2 else "#EDF3F8"))
        if col:
            cell.get_text().set_color(COLORS[METHODS[col-1]])

    fig.text(.055,.110,"A 记录 SAC 参考在下一时刻的位置，B 记录 MPPI 所选控制在下一时刻的物理预测位置。",
             fontsize=8.6,color="#405669")
    fig.text(.055,.077,"位置误差由这两个计划目标分别与本步施加控制后的实测位置计算。局部放大使用各自比例尺。",
             fontsize=8.6,color="#405669")
    stem = out / "planning_execution_gap_own_plans"
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    fig.savefig(stem.with_suffix(".pdf"))
    plt.close(fig)
    print(stem, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="mpr-figure-font-") as fonts:
        draw(args.output, Path(fonts))

if __name__ == "__main__":
    main()
