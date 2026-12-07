# 纯物理 MPPI 对照

本实验保留 Lattice＋Residual SAC 生成上层参考。MPPI 候选评价只使用物理代价，Reward 和 Terminal Q 权重均为零。参数位于 `mpr_mpc.mppi.tracking.cost_weights`，未配置的项沿用原系数。采样预算、动力学、风险触发、环境终止和严格成功口径沿用同一配置。

| 开发方案 | 修改的物理代价系数 |
|---|---|
| Smooth | 转向修正 0.075，转向变化 0.025 |
| TrackSmooth | 末端横向误差 1.2，航向 0.30，转向修正 0.06，转向变化 0.02 |
| Clearance | 道路 23，障碍物 24，接触风险 22，转向修正 0.06，转向变化 0.02 |

先在 20 张开发图上对比相同 SAC 参考的 1 秒及 2 秒执行，用实际回报、跟踪、jerk、间距和安全容忍线筛选。通过后锁定与 R025 指标最接近的方案，再对上轮 24 个完整回合的地图配对验证。Lattice＋SAC 和 Rules 新跑，原纯物理 P0 与混合 R025 复用历史完整回合。所有新回合核对历史初始观测、车辆、交通、RNG 和几何哈希。结果属于同集回归，报告逐场严格成功和配对区间。

从仓库根目录启动或续跑：

```bash
set -o pipefail
out="$PWD/Experiments/results/exp3_physical_rules/weights_20261201"
mkdir -p "$out"
MUJOCO_GL=egl /home/kzb/anaconda3/envs/tdmpc2/bin/python -u \
  Experiments/exp3_physical_rules/run.py --output-dir "$out" --jobs 4 \
  2>&1 | tee -a "$out/run.log"
```

`locked_rules.json` 保存完整配置；`regression_statistics.json` 和 `REPORT.md` 记录最终结果。严格成功要求到达终点且全程无碰撞。成功率持平时保留平局。
