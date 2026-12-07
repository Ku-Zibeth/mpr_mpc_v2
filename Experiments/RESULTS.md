# 实验数据索引

实验编号沿用目录名称。实验二是 `exp2_execution_gap`，实验三是 `exp3`，控制执行扰动鲁棒性是实验五 `exp5_robustness`。

## 实验二和实验五

两个实验共享场景列表、初始状态、模型与配置。无扰动完整回合只采集一次，用于实验二和实验五的 nominal 对照。

| 数据 | 位置 | 内容 |
|---|---|---|
| 正式 A 基准 | [formal_20261130_184053](results/paper_experiments/formal_20261130_184053/) | 100 个无扰动回合，900 个扰动回合，143 个固定参考 A 分支。旧 B 已清理 |
| 新版混合 B 与 A 配对 | [formal_hybrid_20261202](results/paper_experiments/formal_hybrid_20261202/) | 复用旧 A 并采集 `1:0.25:0` Hybrid B，进度见 `run.log` |
| 早期单图试跑 | [validated_20261130](results/paper_experiments/validated_20261130/) | 20 个完整回合、3 个固定参考配对、核验与绘图 |
| 两图技术短测 | [technical_final_20261130](results/paper_experiments/technical_final_20261130/) | 4 个短测回合、2 个固定参考配对与续跑核验 |

每轮的 `exp2/` 放无扰动遥测、真实轨迹、道路几何、固定起点和固定参考分支。旧 A 的完整回合表位于 [exp2/episodes.csv](results/paper_experiments/formal_20261130_184053/exp2/episodes.csv)，固定分支覆盖见 [fixed_reference_coverage.json](results/paper_experiments/formal_20261130_184053/exp2/fixed_reference_coverage.json)。

每轮的 `exp5/` 放转向增益衰减、噪声和延迟数据。旧 A 的 [summary.csv](results/paper_experiments/formal_20261130_184053/exp5/summary.csv)、[robustness_metrics.csv](results/paper_experiments/formal_20261130_184053/exp5/robustness_metrics.csv) 和 [robustness_auc.csv](results/paper_experiments/formal_20261130_184053/exp5/robustness_auc.csv) 可以直接查看。原始数据在 `telemetry/`、`trajectories/` 和 `road_geometry/`，`completed/` 保存每回合完成记录。完整运行完成后，配对统计、科研图和 `FINAL_REPORT.md` 会写入同一轮目录。

[实验二和五的补充图集](results/paper_experiments/formal_hybrid_20261202/publication_figures/)包含同参考轨迹执行、配对效果、闭环表现与耗时、扰动曲线、配对鲁棒性和 300 ms 延迟案例。每张图提供 PNG 和矢量 PDF。 [同一参考下的执行偏差标注图](results/paper_experiments/formal_hybrid_20261202/publication_figures/left_panel/planning_execution_gap_annotated.pdf)在同起点俯视轨迹上标出横向投影与车身到道路边界的净距。 [各自规划与实际执行对照](results/paper_experiments/formal_hybrid_20261202/publication_figures/left_panel/planning_execution_gap_own_plans.pdf)按 0.1 秒控制周期配对 A 的 SAC 参考位置和 B 的 MPPI 物理预测位置与各自实测位置。

[实验二执行曲线](results/paper_experiments/formal_hybrid_20261202/publication_figures/left_panel/execution_curves/)包含 100 个配对场景的逐步位置误差、场景 2099354 的执行时序，以及全组安全边距、平顺性和耗时的累计分布。

## 实验三与固定 100 场景基准

| 数据 | 位置 |
|---|---|
| 实验三同场景复测的候选、统计、图表与报告 | [retained_retest_20261202](results/exp3/retained_retest_20261202/) |
| 纯物理权重筛选及最终校准 | [exp3_physical_rules](results/exp3_physical_rules/) |
| 纯物理与混合 MPPI 各 100 回合 | [retained_pair_selected100_20261202](results/benchmark/retained_pair_selected100_20261202/) |
| 原版 TD-MPC2 与旧 WM Elite 固定 100 场景结果 | [benchmark](results/benchmark/) |

`Experiments/results/` 保存本机实验输出。旧 `logs/` 路径为链接，供旧命令、运行中的进程和历史清单继续访问同一份数据。
