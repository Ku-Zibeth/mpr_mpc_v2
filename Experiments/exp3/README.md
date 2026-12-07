# 实验三：两种保留版 MPPI 的同场景复测

使用 `profiles/selected.yaml`、本地 WM200k＋SAC300k 权重和 `profiles/retained_mppi.yaml` 中的 **Physical** 和 **Hybrid**，两组共享新注册的同一批地图。

1. 从每张地图的纯物理运行中取首个符合条件的风险起点，固定相同状态和参考路径。在物理 Top-8 中找近分轨迹，分别收集物理代价、世界模型预测的五步 Reward 与相同五步控制的真实收益。记录候选分差及真实排序，按地图做区间估计。
2. 在同一状态及同一条冻结 SAC 参考下进行 1 秒与可覆盖情况下的 2 秒闭环比较。随后对同一批地图的两种控制器各跑完整回合，报告严格成功、路线完成、实际收益、安全、跟踪、jerk 和耗时。

两套保留控制器的物理代价系数有差别。第二层衡量实际整套控制器差异，第一层同一候选池用于单独考察 WM 的短期信息。

需要在仓库根目录运行：

```bash
set -o pipefail
out="$PWD/Experiments/results/exp3/retained_retest_20261202"
mkdir -p "$out"
MUJOCO_GL=egl /home/kzb/anaconda3/envs/tdmpc2/bin/python -u \
  Experiments/exp3/retest.py --output-dir "$out" --jobs 4 --scenario-count 16 \
  2>&1 | tee -a "$out/run.log"
```

用相同参数可跳过已完成地图。结果为 `REPORT.md`、`layer1_statistics.json`、`layer2_statistics.json`、逐图与逐候选 CSV，以及 `figures/`（PNG、PDF、SVG）。本轮新采集数据。旧结果已清理，之前的诊断代码仅供参考。
