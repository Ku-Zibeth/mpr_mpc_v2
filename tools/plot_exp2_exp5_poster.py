"""Draw a two-panel experiment poster from saved MetaDrive runs."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from plot_exp2_exp5 import A, B, ROOT, read_csv

RUN = ROOT / "Experiments/results/paper_experiments/formal_hybrid_20261202"
OUT = RUN / "publication_figures/left_panel"
SCENES = (2001333, 2040006)
BLUE, ORANGE = "#2B6495", "#C55B34"


def scene_index(path, field):
    return {(row[field], int(row["scenario"])): row for row in read_csv(path)}


def header(fig, top, bottom, title):
    from matplotlib.patches import Rectangle

    x, width = .024, .952
    fig.add_artist(Rectangle((x, bottom), width, top-bottom, transform=fig.transFigure,
                             fc="none", ec="#8EA9CA", lw=1.1, zorder=0))
    height = .054 if fig.get_figheight() > 6 else .10
    fig.add_artist(Rectangle((x, top-height), width, height, transform=fig.transFigure,
                             fc="#DEEBF6", ec="none", zorder=0))
    fig.text(.5, top-height/2, title, ha="center", va="center",
             fontsize=18, weight="bold", color="#183D63")


def perturbation_plots(fig, upper, lower, summary):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import PercentFormatter

    panels = [
        ("gain", "转向增益衰减", ["0%", "5%", "10%"], [0, .05, .1]),
        ("noise", "转向高斯噪声", ["0", "0.02", "0.05"], [0, .02, .05]),
        ("delay", "转向执行延迟", ["0", "100", "200"], [0, 1, 2]),
    ]
    grid = fig.add_gridspec(1, 3, left=.086, right=.944, top=upper, bottom=lower, wspace=.29)
    for idx, (kind, title, ticks, levels) in enumerate(panels):
        x = np.arange(len(levels))
        ax = fig.add_subplot(grid[0, idx])
        ax.set_facecolor("#F3F6FA")
        for method, color, offset in ((A, BLUE, -.173), (B, ORANGE, .173)):
            rows = [summary[method, "nominal", 0], *(summary[method, kind, s] for s in levels[1:])]
            complete = np.array([r["route_completion"] for r in rows])
            success = np.array([r["success"] for r in rows])
            ax.bar(x + offset, complete, width=.314, color=color, alpha=.24, zorder=2)
            ax.bar(x + offset, success, width=.314, color=color, alpha=.90, zorder=3)
            ax.plot(x + offset, success, ls="--", marker="o", ms=3.8, color=color,
                    markeredgecolor="white", markeredgewidth=.72, zorder=4)
            for xi, val in zip(x + offset, success):
                ax.annotate(f"{val:.0%}", (xi, val), xytext=(0, -12),
                            textcoords="offset points", ha="center", va="center",
                            color="white", fontsize=8.5, weight="bold", zorder=5)
        ax.set(xticks=x, xticklabels=ticks, ylim=(.51, 1.013), xlim=(-.48, x[-1] + .48),
               yticks=np.arange(.6, 1.001, .1),
               title=f"({chr(97+idx)}) {title}", xlabel=["衰减比例", "噪声标准差 σ", "延迟（ms）"][idx])
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.grid(axis="y", color="white", lw=1)
        ax.set_axisbelow(True)
        if idx == 0:
            ax.set_ylabel("成功率 / 路线完成率")
    handles = [
        Line2D([], [], color=BLUE, ls="--", marker="o", label="A  Lattice + SAC"),
        Line2D([], [], color=ORANGE, ls="--", marker="o", label="B  混合 MPPI"),
        Patch(fc="#53789D", label="实色  严格成功率"),
        Patch(fc="#53789D", alpha=.24, label="浅色  平均路线完成率"),
    ]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.5, lower-.076 if fig.get_figheight() < 6 else lower-.049),
               ncol=4, frameon=False, fontsize=9.4, columnspacing=1.7)


def best_zoom(baseline, hybrid):
    """Find a visible interior difference using arc-distance neighborhoods."""
    from shapely import LineString, distance, points

    base = baseline
    i = np.arange(len(base))
    inner = (i >= .17*len(base)) & (i <= .80*len(base))
    # Compare to continuous polylines so different speeds and sampling densities
    # do not create artificial separation.
    separation = distance(points(base), LineString(hybrid))
    ranked = np.where(inner, separation, -np.inf)
    at = int(ranked.argmax())
    return base[at]


def map_axis(ax, geo, transform):
    from Experiments.plotting.road_renderer import road

    road(ax, geo)
    for artist in [*ax.patches, *ax.lines]:
        artist.set_transform(transform+ax.transData)
    ax.set(xlabel=None, ylabel=None, xticks=[], yticks=[])
    for line in ax.lines:
        line.set(color="#ADB6BC", lw=.35, alpha=.66)
    for patch in ax.patches:
        if patch.get_zorder() == 0:
            patch.set(facecolor="#EFF2F4", edgecolor="#A8B2BA", lw=.42)


def trajectories_plot(fig, upper, lower, data):
    from matplotlib.lines import Line2D
    from matplotlib.transforms import Affine2D

    grid = fig.add_gridspec(1, 2, left=.05, right=.95, top=upper, bottom=lower, wspace=.13)
    colors = [BLUE, ORANGE]
    styles = ["--", "-"]
    for col, (scene, geo, trajectories, lengths) in enumerate(data):
        ax = fig.add_subplot(grid[0,col])
        points = np.concatenate(trajectories)
        zoom = best_zoom(*trajectories)
        # Put the longer map dimension along the poster width.
        if np.ptp(points[:,1]) > 1.25*np.ptp(points[:,0]):
            transform = Affine2D().rotate_deg(90)
        else:
            transform = Affine2D()
        points = transform.transform(points)
        zoom = transform.transform(zoom)
        lo, hi = points.min(0)-10., points.max(0)+10.
        map_axis(ax, geo, transform)
        ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), anchor="C")
        ax.set_title(f"({chr(97+col)}) 场景 {scene}  |  两种策略均到达终点", fontsize=10.5, pad=7)
        paths = [transform.transform(path) for path in trajectories]
        # Place the inset in the corner with most clearance from the two paths.
        norm = (points-lo)/(hi-lo)
        candidates = [(.02, .51), (.63, .51), (.02, .035), (.63, .035)]
        def clearance(corner):
            center = np.asarray(corner)+[.175,.225]
            return np.linalg.norm(norm-center, axis=1).min()
        ix, iy = max(candidates, key=clearance)
        detail = ax.inset_axes([ix, iy, .35, .45], zorder=8)
        map_axis(detail, geo, transform)
        detail.set(xlim=(zoom[0]-6.3, zoom[0]+6.3), ylim=(zoom[1]-6.3, zoom[1]+6.3))
        detail.patch.set(facecolor="white")
        for spine in detail.spines.values():
            spine.set(visible=True, color="#556C82", linewidth=.8)
        detail.set_title("局部放大（约 13 m）", fontsize=7.4, color="#314C64", pad=3)
        # Draw the dashed baseline on top where the trajectories overlap.
        for path, color, style, width, zorder in zip(paths, colors, styles, (1.15, 1.60), (4.1, 4.0)):
            ax.plot(*path.T, color=color, ls=style, lw=width, zorder=zorder)
            detail.plot(*path.T, color=color, ls=style, lw=width+.2, zorder=zorder)
        ax.scatter(*paths[0][0], color="#177857", ec="white", s=41, zorder=7)
        ax.scatter(*paths[-1][-1], color="#2B3950", marker="*", ec="white", s=95, zorder=7)
        if max(lengths) < 100:
            raise ValueError("Unexpected short trajectory in complete-route panel")
        ax.indicate_inset_zoom(detail, edgecolor="#556C82", linewidth=.75, alpha=.75)
    names = ["Lattice + SAC", "Lattice + SAC + 混合 MPPI"]
    handles = [Line2D([], [], color=c, ls=ls, label=name) for c,ls,name in zip(colors, styles, names)]
    handles += [
        Line2D([], [], marker="o", color="#177857", ls="none", label="起点"),
        Line2D([], [], marker="*", color="#2B3950", ls="none", label="到达终点"),
    ]
    fig.legend(handles=handles, ncol=len(handles), frameon=False, fontsize=9, columnspacing=1.35, loc="center",
               bbox_to_anchor=(.5, lower-.043 if fig.get_figheight()>6 else lower-.079))


def configure_poster_style(font_dir):
    import matplotlib.pyplot as plt
    from fontTools.ttLib import TTCollection
    from matplotlib import font_manager

    # Matplotlib registers only face zero of a TTC. Extract the SC face.
    for weight in ("Regular", "Bold"):
        source = Path(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc")
        face = font_dir / f"NotoSansCJKsc-{weight}.otf"
        collection = TTCollection(source, lazy=True)
        try:
            next(font for font in collection.fonts if font["name"].getDebugName(1) == "Noto Sans CJK SC").save(face)
        finally:
            collection.close()
        font_manager.fontManager.addfont(face)

    logging.getLogger("fontTools").setLevel(logging.WARNING)
    plt.rcParams.update({
        "font.family": ["Noto Sans CJK SC", "DejaVu Sans"], "font.size": 9.6,
        "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#9DAFBD", "pdf.fonttype": 42,
    })

def draw(out, font_dir):
    import matplotlib.pyplot as plt

    configure_poster_style(font_dir)
    nominal = scene_index(RUN / "exp2/episodes.csv", "method")
    summary = {(r["method"], r["condition"], r["severity"]): r
               for r in json.loads((RUN / "exp5/summary.json").read_text())}
    data = []
    for scene in SCENES:
        with np.load(RUN / nominal[A, scene]["trajectory_path"]) as ar:
            a = ar["positions"]
        with np.load(RUN / nominal[B, scene]["trajectory_path"]) as ar:
            b = ar["positions"]
        rows = [nominal[method, scene] for method in (A, B)]
        expected = [int(row["length"]) for row in rows]
        assert all(row["end_reason"] == "arrive_dest" for row in rows)
        assert [len(path)-1 for path in (a,b)] == expected
        assert np.allclose(a[0], b[0], rtol=0, atol=1e-5)
        geo = json.loads((RUN / nominal[A, scene]["road_geometry_path"]).read_text())
        data.append((scene, geo, (a, b), expected))

    combined = plt.figure(figsize=(12.4, 10.2), facecolor="white")
    header(combined, .968, .523, "控制扰动下的闭环表现")
    perturbation_plots(combined, .878, .613, summary)
    header(combined, .495, .04, "典型场景的完整闭环轨迹对比")
    trajectories_plot(combined, .414, .109, data)
    top = plt.figure(figsize=(12.4, 4.7), facecolor="white")
    header(top, .951, .053, "控制扰动下的闭环表现")
    perturbation_plots(top, .770, .267, summary)
    bottom = plt.figure(figsize=(12.4, 4.9), facecolor="white")
    header(bottom, .951, .044, "典型场景的完整闭环轨迹对比")
    trajectories_plot(bottom, .780, .199, data)
    for fig, name in [(combined, "left_panel_two_figures"), (top, "top_perturbation"),
                      (bottom, "bottom_full_trajectories")]:
        fig.savefig(out / f"{name}.png", dpi=300)
        fig.savefig(out / f"{name}.pdf")
        plt.close(fig)
        print(f"Saved {name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="mpr-figure-font-") as font_dir:
        draw(out, Path(font_dir))


if __name__ == "__main__":
    main()
