# 保留文件索引

| 内容 | 路径 |
|---|---|
| Lattice、Residual SAC、World Model | [lattice](../lattice/)、[residual_rl](../residual_rl/)、[tdmpc2](../tdmpc2/)、[本地权重说明](../models/README.md) |
| 当前纯物理 MPPI 和混合 MPPI | [统一选项](../profiles/retained_mppi.yaml)、[20/22/23 场配对报告](../logs/exp3_physical_rules/downshift_20261201/REPORT.md) |
| 实验 2 和控制扰动实验 | [说明及入口](../Experiments/README.md)、[2000 回合和 143 个固定参考分支的正式报告](../logs/paper_experiments/formal_20261130_184053/FINAL_REPORT.md) |
| 实验 3 | [复测协议与入口](../Experiments/exp3/README.md)、[新结果与科研图表](../logs/exp3/retained_retest_20261202/) |
| 固定 100 场景旧四组 | [回合、严格口径、失败场景](selected_run/RESULTS.md) |
| 原版 TD-MPC2 和旧 WM Elite 100 场景 | [原版结果](../logs/benchmark/tdmpc2_original_selected100_20261123_194006/)、[WM Elite 结果](../logs/benchmark/wm_elite_fixed100_20261126_000804/) |
| 六方法可视化 | [双视角 GIF 和状态入口](../Visualization/) |

控制扰动实验在原始实验计划和代码里使用 `exp5`。正式结果目录保留运行时的源代码快照，以便按相同采集协议核验或复画。旧 WM Elite 的 `λ=0.5` 加 Q 是历史对照，当前统一选项的 Hybrid 为 `1:0.25:0`。

`logs/`、本地模型权重和生成的 GIF 按原忽略规则留在本机。被停用的 Hybrid4 源码、失败与早期试验记录移至本项目同级的 `mpr_mpc_v2_archive_20261202/`，其中 `cleanup_manifest.json` 记录迁移和删除清单。
