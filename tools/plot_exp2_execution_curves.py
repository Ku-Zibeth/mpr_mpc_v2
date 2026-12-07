"""Supplement the Experiment 2 trajectory figure with measured execution curves."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from plot_exp2_exp5 import A, B, actual_xy, steps, values
from plot_exp2_exp5_poster import BLUE, ORANGE, OUT, RUN, configure_poster_style, header, scene_index
from plot_exp2_own_plan_gap import SCENE, planned_xy

METHODS = (A, B)
COLORS = {A: BLUE, B: ORANGE}
LABELS = {A: "A  Lattice + SAC", B: "B  Lattice + SAC + 混合 MPPI"}
GRAY = "#64788A"
BIN_EDGES = np.linspace(0., 1., 11)


def finish(fig, output, captions):
    import matplotlib.pyplot as plt

    for i, caption in enumerate(captions):
        fig.text(.06, .103-i*.027, caption, color="#43596B", fontsize=8.5)
    fig.savefig(output.with_suffix(".png"), dpi=300)
    fig.savefig(output.with_suffix(".pdf"))
    plt.close(fig)
    print(f"Saved {output.name}", flush=True)


def setup(fig, title, nrows, ncols, *, top=.83):
    from matplotlib.lines import Line2D

    header(fig, .965, .041, title)
    fig.legend(handles=[Line2D([], [], color=COLORS[m], lw=2, label=LABELS[m]) for m in METHODS],
               ncol=2, loc="center", bbox_to_anchor=(.5,.875), frameon=False, fontsize=10)
    return fig.add_gridspec(nrows, ncols, left=.09, right=.945, top=top, bottom=.191,
                            hspace=.57, wspace=.34)


def style_panel(ax, title, xlabel, ylabel):
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.title.set_ha("left")
    ax.title.set_position((0,1.))
    ax.set_axisbelow(True)
    ax.grid(which="major", color="#DCE5EC", alpha=.65, lw=.7)


def ecdf(ax, populations):
    for method, population in populations.items():
        v = np.sort(np.asarray(population, dtype=float))
        v = v[np.isfinite(v)]
        if len(v) == 0:
            raise ValueError("No finite observations to draw")
        ax.step(np.r_[v[0], v], 100*np.arange(len(v)+1)/len(v), color=COLORS[method], lw=1.75,
                where="post")
    ax.set_ylim(0, 103)


def read_trace(scene, method, episode, dt):
    records = steps(RUN / episode["telemetry_path"])
    if (len(records) != int(episode["length"]) or not records[-1]["done"]
            or not np.allclose(values(records, "post_time")-values(records, "pre_time"), dt)):
        raise ValueError(f"Incomplete or misaligned trajectory: {scene}/{method}")
    actual = actual_xy(records)[1:]
    planned = planned_xy(method, records, dt)
    err = np.linalg.norm(planned-actual, axis=1)*100
    if not np.isfinite(err).all():
        raise ValueError(f"Invalid position error: {scene}/{method}")
    return records, err


def trace_figure(out, pair):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(12.4, 10.0), facecolor="white")
    grid = setup(fig, f"实验二  ·  场景 {SCENE} 的闭环执行曲线", 4, 2)
    panels = [
        ("route_completion","路线完成进度","完成率（%）",100),
        ("ego_speed_mps","实际车速","速度（m/s）",1),
        ("applied_steering","转向控制","归一化转向量",1),
        ("applied_throttle_brake","纵向控制","归一化油门 / 制动",1),
        ("actual_road_boundary_clearance","车身到道路边界的净距","净距（m）",1),
        ("lateral_jerk","实测横向 jerk","横向 jerk（m/s³）",1),
        ("planning_execution_risk_gap","实测几何风险与 SAC 参考的差","几何风险差",1),
        ("total_planning_ms","逐步规划耗时","耗时（ms）",1),
    ]
    for index,(field,title,ylabel,scale) in enumerate(panels):
        ax = fig.add_subplot(grid[index//2,index%2])
        for method, records in pair.items():
            # Commands take effect at the beginning of a step. Measurements use
            # the time at the end of the corresponding control interval.
            if field.startswith("applied_"):
                t = np.r_[values(records, "pre_time"), records[-1]["post_time"]]
                u = scale*values(records, field)
                ax.step(t, np.r_[u,u[-1]], color=COLORS[method], where="post", lw=1.1)
            else:
                ax.plot(values(records,"post_time"), scale*values(records,field), color=COLORS[method], lw=1.20)
        if field == "applied_steering":
            hybrid = pair[B]
            t = np.r_[values(hybrid,"pre_time"),hybrid[-1]["post_time"]]
            u = values(hybrid, "nominal_steering")
            ax.step(t, np.r_[u,u[-1]], color="#673A2D", alpha=.88, ls="--", lw=.85, where="post",
                    label="B 的 MPPI 修正前")
            ax.legend(loc="upper right", framealpha=.94, fontsize=7.5)
        if field == "total_planning_ms":
            ax.axhline(100, color=GRAY, ls="--", lw=.8, label="100 ms 参考控制周期")
            ax.legend(loc="upper right", fontsize=7.5)
        if field in ("actual_road_boundary_clearance","planning_execution_risk_gap"):
            ax.axhline(0, color=GRAY, lw=.65)
        ax.set_xlim(left=0)
        style_panel(ax, f"({chr(97+index)}) {title}", "仿真时间（s）" if index>=6 else "", ylabel)
    finish(fig,out/"02_scene_execution_time_series",[
        "转向与油门曲线使用施加控制前的时间戳，车速、净距和 jerk 使用响应后的时间戳。",
        "几何风险差沿用原实验二定义：每组实际执行风险减去本组 SAC 参考位置的风险。"
    ])


def summarize_trace(records, error):
    progress = values(records, "route_completion")
    bins = np.clip(np.searchsorted(BIN_EDGES, progress, side="right")-1, 0, len(BIN_EDGES)-2)
    per_bin = np.array([np.median(error[bins==i]) if np.any(bins==i) else np.nan
                        for i in range(len(BIN_EDGES)-1)])
    return np.sqrt(np.mean(error**2)), np.percentile(error,95), per_bin


def error_figure(out, scenarios, errors, progress):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(12.4, 7.4), facecolor="white")
    grid = setup(fig,"实验二  ·  100 个场景的逐步规划–执行位置误差",2,2)
    ax = fig.add_subplot(grid[0,0])
    rank = np.arange(1,len(scenarios)+1)
    for method in METHODS:
        ax.plot(rank, errors[method][:,0], "o-", color=COLORS[method], lw=1., ms=2.3, alpha=.9)
    style_panel(ax,"(a) 同场景的全程位置误差","固定场景顺序","单场景 RMSE（cm）")

    ax = fig.add_subplot(grid[0,1])
    ecdf(ax,{m: errors[m][:,0] for m in METHODS})
    style_panel(ax,"(b) 全程位置误差的场景分布","单场景 RMSE（cm）","累计场景占比（%）")

    ax = fig.add_subplot(grid[1,0])
    diff = errors[B][:,0]-errors[A][:,0]
    ax.plot(rank,diff, "o-", color="#3F617D", ms=2.1, lw=1.)
    ax.axhline(0,color=GRAY,ls="--",lw=.8)
    style_panel(ax,"(c) 同场景位置误差差值","固定场景顺序","RMSE 差 B − A（cm）")

    ax = fig.add_subplot(grid[1,1])
    common = np.isfinite(progress[A]) & np.isfinite(progress[B])
    location = 100*(BIN_EDGES[:-1]+BIN_EDGES[1:])/2
    for method in METHODS:
        data = np.where(common, progress[method], np.nan)
        quartiles = np.nanpercentile(data,[25,50,75],axis=0)
        ax.plot(location,quartiles[1],"o-",color=COLORS[method],lw=1.6,ms=3.3)
        ax.fill_between(location,quartiles[0],quartiles[2],color=COLORS[method],alpha=.15)
    count = common.sum(0)
    for point,n in zip(location,count):
        ax.text(point, .94, str(n), transform=ax.get_xaxis_transform(),
                ha="center", va="top", color=GRAY, fontsize=6.9)
    style_panel(ax,"(d) 分路程进度的误差中位数","路线进度区间中心（%）","位置误差（cm）")
    ax.margins(y=.16)
    finish(fig,out/"01_own_plan_error_curves",[
        "A 对齐 SAC 参考位置，B 对齐 MPPI 所选控制的物理预测位置；二者均取当前状态后 0.1 秒的目标，与实测位置求二维距离。",
        "图 (d) 先求每个场景在各区间内的误差中位数，再汇总两组均到达该区间的场景。阴影是四分位范围，上方数字是配对场景数。"
    ])


def cohort_figure(out, scenes, episodes):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(12.4, 7.15), facecolor="white")
    grid = setup(fig,"实验二  ·  100 个场景的安全边距、平顺性与耗时分布",2,3)
    panels = [
        ("road_clearance_minimum","最小车身–道路边界净距","道路净距（m）",0),
        ("lateral_jerk_rms","横向 jerk RMS","横向 jerk RMS（m/s³）",None),
        ("steering_rate_rms","转向变化率 RMS","转向变化率 RMS（1/s）",None),
        ("sum_cost","回合累计安全代价","回合累计代价",None),
        ("total_planning_p95_ms","每回合规划耗时 P95","P95 规划耗时（ms）",100),
        ("final_route_completion","最终路线完成率","路线完成率（%）",None),
    ]
    for i,(field,title,xlabel,marker) in enumerate(panels):
        ax = fig.add_subplot(grid[i//3,i%3])
        scale = 100 if field=="final_route_completion" else 1
        groups = {m: [scale*float(episodes[m,scene][field] or "nan") for scene in scenes] for m in METHODS}
        ecdf(ax,groups)
        if marker is not None:
            ax.axvline(marker,color=GRAY,lw=.65,ls="--")
        style_panel(ax,f"({chr(97+i)}) {title}",xlabel,"累计场景占比（%）")
    finish(fig,out/"03_execution_metric_distributions",[
        "每个场景贡献一个完整回合统计量。累计分布曲线包含失败回合。",
        "道路净距负值表示车身轮廓超出测量参考边界。耗时面板虚线为 100 ms 参考控制周期。"
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUT/"execution_curves")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((RUN/"manifest.json").read_text())
    dt = manifest["protocol"]["control_dt"]
    scenes = manifest["scenarios"]
    episodes = scene_index(RUN/"exp2/episodes.csv","method")
    if len(scenes)!=100 or len(episodes)!=2*len(scenes):
        raise ValueError("Expected all 100 nominal scenario pairs")
    errors = {m: [] for m in METHODS}
    progress = {m: [] for m in METHODS}
    pair = {}
    for k,scene in enumerate(scenes,1):
        if episodes[A,scene]["initial_hashes"] != episodes[B,scene]["initial_hashes"]:
            raise ValueError(f"Initial state mismatch: {scene}")
        for method in METHODS:
            records, err = read_trace(scene,method,episodes[method,scene],dt)
            rmse,p95,bins = summarize_trace(records,err)
            errors[method].append((rmse,p95))
            progress[method].append(bins)
            if scene == SCENE:
                pair[method] = records
        if k==1 or k%10==0:
            print(f"Loaded {k}/{len(scenes)} paired scenes", flush=True)
    errors = {m: np.asarray(block) for m,block in errors.items()}
    progress = {m: np.asarray(block) for m,block in progress.items()}
    with (args.output/"scene_position_error.csv").open("w",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["scene_index","scenario","A_rmse_cm","B_rmse_cm","B_minus_A_rmse_cm","A_p95_cm","B_p95_cm"])
        for i,scene in enumerate(scenes):
            a,b = (errors[m][i] for m in METHODS)
            writer.writerow([i+1,scene,a[0],b[0],b[0]-a[0],a[1],b[1]])
    diff = errors[B][:,0]-errors[A][:,0]
    stats = {"paired_scenes": len(scenes),
             "mean_scene_rmse_cm": {m: float(errors[m][:,0].mean()) for m in METHODS},
             "median_scene_rmse_cm": {m: float(np.median(errors[m][:,0])) for m in METHODS},
             "B_lower_larger_equal_rmse_counts": [int(np.sum(diff<0)),int(np.sum(diff>0)),int(np.sum(diff==0))]}
    (args.output/"position_error_summary.json").write_text(json.dumps(stats,indent=2)+"\n")
    with TemporaryDirectory(prefix="mpr-curve-font-") as path:
        configure_poster_style(Path(path))
        error_figure(args.output,scenes,errors,progress)
        trace_figure(args.output,pair)
        cohort_figure(args.output,scenes,episodes)
    print(json.dumps(stats,indent=2), flush=True)


if __name__ == "__main__":
    main()
