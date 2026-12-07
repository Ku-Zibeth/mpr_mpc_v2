"""Draw Experiment 2's plan–execution gap on a measured, paired map."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from plot_exp2_exp5 import A, B, actual_xy, read_csv, steps
from plot_exp2_exp5_poster import BLUE, ORANGE, OUT, RUN, configure_poster_style, header, map_axis

SCENE = 2099354
ORIGIN = 150
REF = "#5C6570"
COLORS = {A: BLUE, B: ORANGE}
STYLES = {A: "--", B: "-"}
NAMES = {A: "A  Lattice + SAC", B: "B  Lattice + SAC + 混合 MPPI"}


def projection(row, reference):
    # Recover the same arc projection used by the recorded lateral error.
    delta = np.diff(reference, axis=0)
    length = np.linalg.norm(delta, axis=1)
    keep = length > 1e-8
    start, delta, length = reference[:-1][keep], delta[keep], length[keep]
    arc = np.r_[0., np.cumsum(length)]
    segment = row["projection_segment"]
    foot = start[segment] + (row["projected_arc"] - arc[segment]) * delta[segment]/length[segment]
    normal = np.array([-delta[segment, 1], delta[segment, 0]])/length[segment]
    position = np.array([row["ego_x"], row["ego_y"]])
    if not np.isclose((position-foot) @ normal, row["actual_lateral_tracking_error"], atol=1e-9):
        raise ValueError("Projection does not match the recorded lateral error")
    return foot


def draw(out, font_dir):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import ConnectionPatch, Polygon as Patch, Rectangle
    from matplotlib.transforms import Affine2D
    from shapely.geometry import Polygon, shape
    from shapely.ops import nearest_points
    from Experiments.common.geometry_metrics import corners

    configure_poster_style(font_dir)
    source = RUN / f"exp2/fixed_reference_pairs/{SCENE}_{ORIGIN}"
    pair = json.loads((source / "pair.json").read_text())
    geometry = json.loads((source / f"{A}_road.json").read_text())
    route_boundary = shape(geometry["route_road"]).boundary
    rows = {m: steps(source / f"{m}.jsonl.gz") for m in (A, B)}
    paths = {m: actual_xy(trace) for m, trace in rows.items()}
    if any(len(trace) != 10 for trace in rows.values()) or not np.allclose(paths[A][0], paths[B][0]):
        raise ValueError("Expected a paired 1 s trace from the same initial state")
    if not pair["reference_frozen"] or any(row_a["reference_pose"] != row_b["reference_pose"]
                                           for row_a, row_b in zip(rows[A], rows[B])):
        raise ValueError("Expected a frozen common reference")
    ref = np.asarray(pair["fixed_reference"]["xy"])
    ref_t = np.asarray(pair["fixed_reference"]["t"])
    stop = rows[A][-1]["post_time"]
    ref_draw = np.vstack([ref[ref_t < stop], rows[A][-1]["reference_pose"][:2]])

    footprint, clearance, feet = {}, {}, {}
    for method, trace in rows.items():
        last = trace[-1]
        pose = last["post"]
        footprint[method] = corners([pose[k] for k in ("x", "y", "heading")], pose["length"], pose["width"])
        body = Polygon(footprint[method])
        q, u = nearest_points(body, route_boundary)
        if not np.isclose(q.distance(u), last["actual_road_boundary_clearance"], atol=1e-8):
            raise ValueError("Drawn clearance segment does not match the logged final clearance")
        clearance[method] = np.array([q.coords[0], u.coords[0]])
        feet[method] = projection(last, ref)

    metrics = {r["method"]: r for r in read_csv(RUN / "exp2/fixed_reference_metrics.csv")
               if (int(r["scenario"]), int(r["origin_step"]), int(r["window_steps"])) == (SCENE, ORIGIN, 10)}
    for method in rows:
        if not np.isclose(float(metrics[method]["common_road_clearance_minimum"]),
                          rows[method][-1]["actual_road_boundary_clearance"]):
            raise ValueError("Example no longer has its minimum clearance at the annotated last step")

    fig = plt.figure(figsize=(12.4, 6.35), facecolor="white")
    header(fig, .96, .045, "实验二  ·  同一规划参考下的执行偏差")
    fig.text(.055, .878, f"场景 {SCENE}   |   第 {ORIGIN} 步分支   |   同起点、同一条冻结 SAC 参考   |   1 秒闭环实测",
             fontsize=10, color="#314659")
    corrections = [row["mppi_abs_steering_correction"] for row in rows[B]]
    fig.text(.945, .878, f"B 最大转向修正 {max(corrections):.3f}（归一化）",
             ha="right", fontsize=9.4, color=COLORS[B])

    # Orient the map along the approach so the short trajectory reads left-to-right.
    start = paths[A][0]
    heading = rows[A][0]["pre"]["heading"]
    transform = Affine2D().translate(*(-start)).rotate(-heading)
    ax = fig.add_axes([.060, .231, .54, .585])
    map_axis(ax, geometry, transform)
    boundaries = route_boundary.geoms if hasattr(route_boundary, "geoms") else [route_boundary]
    for line in boundaries:
        ax.plot(*transform.transform(np.asarray(line.coords)).T, color="#8293A0", lw=.65, zorder=1.3)
    ax.plot(*transform.transform(ref_draw).T, color=REF, ls=":", lw=2., zorder=4)
    for method in (B, A):
        xy = transform.transform(paths[method])
        ax.plot(*xy.T, color=COLORS[method], ls=STYLES[method], lw=2.0, zorder=5)
        ax.add_patch(Patch(transform.transform(footprint[method]), closed=True, facecolor="none",
                           edgecolor=COLORS[method], ls=STYLES[method], lw=1.30, zorder=4))
        ax.scatter(*xy[-1], s=32, color=COLORS[method], edgecolor="white", lw=.6, zorder=7)
    ax.scatter(0., 0., s=44, color="#1B794F", edgecolor="white", lw=.7, zorder=7)
    ax.annotate("共同起点", (0.,0.), xytext=(-.28, -.70), color="#136344", fontsize=9)
    ax.set(xlim=(-.72, 10.12), ylim=(-2.48, 2.48))
    ax.set_title("（a）俯视图：参考轨迹、执行轨迹与 1 秒末车身轮廓", loc="left", fontsize=10.5)
    for method, text_xy in ((A, (5.7,-1.80)), (B, (7.75,-2.18))):
        q, u = transform.transform(clearance[method])
        color = COLORS[method]
        ax.annotate("", u, q, arrowprops=dict(arrowstyle="<->", color=color, lw=1.35), zorder=8)
        ax.annotate(f"{method[0]}  {rows[method][-1]['actual_road_boundary_clearance']*100:.1f} cm",
                    (q+u)/2, text_xy, fontsize=9, color=color,
                    arrowprops=dict(arrowstyle="-", color=color, lw=.8, connectionstyle="arc3,rad=.08"),
                    bbox=dict(facecolor="white", edgecolor="none", alpha=.9, pad=1.3), zorder=9)
    ax.text(.012, .05, "双箭头：车身到道路边界", transform=ax.transAxes, fontsize=8.3, color="#4D6072")

    # Mark the magnified region on the surveyed map and show real perpendiculars
    # to the reference rather than the distance to a different time sample.
    local_points = transform.transform(np.vstack([paths[m][-1] for m in rows] + list(feet.values())))
    lo, hi = local_points.min(0)-.16, local_points.max(0)+.16
    ax.add_patch(Rectangle(lo, *(hi-lo), linewidth=.8, ls="--", fill=False, edgecolor="#71889A", zorder=9))

    zoom = fig.add_axes([.662, .542, .269, .246])
    foot = feet[A]
    segment = rows[A][-1]["projection_segment"]
    tangent = ref[segment+1]-ref[segment]
    zoom_transform = Affine2D().translate(*(-foot)).rotate(-np.arctan2(tangent[1], tangent[0]))
    for method in (B, A):
        path = zoom_transform.transform(paths[method])
        zoom.plot(*path.T, color=COLORS[method], ls=STYLES[method], lw=1.85, zorder=3)
    zoom.plot(*zoom_transform.transform(ref_draw).T, color=REF, ls=":", lw=1.75, zorder=2)
    zoom.set_facecolor("#F5F8FA")
    for spine in zoom.spines.values():
        spine.set(visible=True, color="#A8B8C7", linewidth=.7)
    zoom.set(xlim=(-.77, .72), ylim=(-.43, .15), xticks=[], yticks=[])
    zoom.set_aspect("equal", adjustable="box")
    zoom.set_title("（b）局部放大：1 秒末横向投影误差", fontsize=10.5)
    for method, label in ((A, (.15,-.34)), (B, (-.68,.09))):
        pos = zoom_transform.transform(paths[method][-1])
        zero = zoom_transform.transform(feet[method])
        zoom.annotate("", pos, zero,
                      arrowprops=dict(arrowstyle="<->", lw=1.3, color=COLORS[method], shrinkA=0, shrinkB=0),
                      zorder=4)
        zoom.scatter(*pos, c=COLORS[method], s=29, edgecolor="white", linewidth=.5, zorder=5)
        zoom.annotate(f"{method[0]}  {abs(rows[method][-1]['actual_lateral_tracking_error'])*100:.1f} cm",
                      (pos+zero)/2, label, color=COLORS[method], fontsize=9.1,
                      arrowprops=dict(arrowstyle="-", lw=.7, color=COLORS[method]), zorder=5)
    fig.add_artist(ConnectionPatch(xyA=(hi[0], hi[1]), coordsA=ax.transData,
                                  xyB=(0., .64), coordsB=zoom.transAxes, color="#91A5B4", lw=.7, ls="--"))

    table_ax = fig.add_axes([.621, .216, .325, .303])
    table_ax.set_axis_off()
    table_ax.set_title("（c）同一 1 秒窗的指标", fontsize=10.5, loc="left", pad=4)
    metrics_to_plot = [
        ("横向 RMSE（cm）", "common_lateral_error_rms", 100, ".1f"),
        ("航向 RMSE（°）", "common_heading_error_rms", 1, ".2f"),
        ("最小道路净距（cm）", "common_road_clearance_minimum", 100, ".1f"),
        ("平均几何风险差", "common_mean_planning_execution_risk_gap", 1, "+.3f"),
        ("横向 jerk RMS（m/s³）", "common_lateral_jerk_rms", 1, ".2f"),
    ]
    texts = [[label, *(format(float(metrics[m][key])*scale, fmt) for m in (A,B))]
             for label, key, scale, fmt in metrics_to_plot]
    table = table_ax.table(cellText=texts, colLabels=["指标", "A", "B"], loc="center",
                           colWidths=[.57,.215,.215], cellLoc="center", bbox=[0, .016, 1, .96])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#E6EFF7" if row == 0 else ("#F5F8FB" if row % 2 else "#EDF3F8"))
        if col in (1, 2):
            cell.get_text().set_color(COLORS[(A,B)[col-1]])
        elif row > 0:
            cell.get_text().set_ha("left")

    handles = [Line2D([],[],color=REF,ls=":",lw=2,label="冻结 SAC 参考"),
               *(Line2D([],[],color=COLORS[m],ls=STYLES[m],lw=2,label=NAMES[m]) for m in (A,B))]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.5,.162), ncol=3, frameon=False, fontsize=9.2)
    fig.text(.055, .112, "局部双箭头表示车身中心到参考轨迹的横向投影。几何风险差 = 实际执行风险 − 参考轨迹风险。",
             fontsize=8.5, color="#405669")
    population = json.loads((RUN / "exp2/fixed_reference_statistics.json").read_text())
    full = next(row for row in population if row["window_steps"] == 10)
    field = "common_lateral_error_rms"
    delta = 1000*full[field]
    lo95 = 1000*full[f"{field}_ci95_low"]
    hi95 = 1000*full[f"{field}_ci95_high"]
    note = (f"全组 {full['paired_origins']} 个同起点配对：横向 RMSE 差（B−A）为 {delta:+.1f} mm，"
            f"95% 区间 [{lo95:+.1f}, {hi95:+.1f}] mm。")
    fig.text(.055, .075, note, fontsize=8.5, color="#405669")
    name = out / "planning_execution_gap_annotated"
    fig.savefig(name.with_suffix(".png"), dpi=300)
    fig.savefig(name.with_suffix(".pdf"))
    plt.close(fig)
    print(name, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="mpr-figure-font-") as fonts:
        draw(args.output, Path(fonts))


if __name__ == "__main__":
    main()
