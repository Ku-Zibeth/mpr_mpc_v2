# Frozen MPR-MPC 论文补充实验

本目录独立实现 Experiment 2（规划–执行偏差）和 Experiment 5（控制执行扰动鲁棒性）。不训练网络，不修改WM/SAC、Lattice、Tracker、Tracking MPPI、环境奖励或原生终止条件。不修改 `profiles/selected.yaml`。控制实验参数在 `config.yaml` 预先固定。

所有本地结果从 [数据索引](RESULTS.md) 进入。当前 Experiment 3 独立入口为 `Experiments/exp3/retest.py`，见 [两种保留版的复测协议](exp3/README.md)。本目录的 `run.sh --experiment all` 只运行实验 2 和 5。

旧正式运行的源代码快照保存在 `formal_20261130_184053/runtime_before_exp3_move.tar.gz`。该轮旧 B 数据已清理，旧 A 的原始数据与配对起点供新版 B 使用。结果迁入 `Experiments/results/` 后，`logs/` 下的原路径通过符号链接兼容已有运行和历史记录。

## 两组方法

| 本轮名称 | 原对应组 | 配置 |
|---|---|---|
| `A_lattice_sac` | 原 `B_lattice_sac` | `world_model_residual_rl`，不启用MPPI |
| `B_mpr_mpc_lambda0p5_q` | `C_full_return_lambda0p5` | `full_mpr_mpc`，WMEliteMPPI **weight=0.5、include_terminal_q=true** |

后者不是短期奖励组 `B_reward_lambda0p5`，也不是 Visualization 中reward-only的E组。物理 Top-8 筛选、每轮WM联合精英权重及原物理最终选择保持原实现；64高斯＋1基准、8精英、4迭代、AR(1)、±0.08、5步物理预测、不直接搜索油门等保持不变。

权重：`models/wm200k_rl300k.pt`，SHA256由 `models/manifest.json` 严格校验。原100场景、seed=20261127、traffic density=0.075、accident probability=0.8、越界容忍0.1m、0.1秒控制周期不变。成功仍为到达且全程无碰撞。

旧CSV/稀疏日志和GIF不包含本轮完整位姿、参考轨迹及同时间车身间距，不能直接补造成新指标。默认重新采集无扰动200回合，并在 `--experiment all` 中由两项实验共享，不再重复跑无扰动。

## 文件结构

```text
Experiments/
  config.yaml / run.sh / run_suite.py
  common/                 冻结模型、真实几何、逐控制周期记录与场景配对统计
  exp2_execution_gap/      完整闭环与真实固定参考分支
  exp5_robustness/         仅在env.step前作用于转向的扰动包装器
  plotting/               真实地图/实际位姿科研图，PDF/SVG/600dpi PNG
  tests/                  扰动、配对、时序、几何与统计回归
  exp3/                   跨空间预测价值：真实候选排序、H1配对、固定参考与完整闭环
  results/                本地实验结果和历史运行档案
```

输出统一在 `Experiments/results/paper_experiments/<run_id>/`，包括manifest、配置、原子完成记录、每回合压缩JSONL、实际轨迹NPZ、实际地图几何、统计表、绘图源数据及 `FINAL_REPORT.md`。同一输出目录严格核对模型、代码和协议，不覆盖旧结果。

## Exp2：执行质量与固定参考分支

每0.1秒记录控制前状态、原Lattice/SAC参考、名义/选中/施加动作及控制后真实状态。横向误差使用带局部弧长约束的连续线段投影，heading使用最短角差；与当前动作对应的上一决策参考对齐。参考时间和pre/post时间分别保存。

实际几何与MPPI预测分开。真实车身采用实际尺寸OBB，交通锥采用仿真对象RADIUS，间距为正分离、零接触、负侵入。道路采用真实导航路线各车道合并后的未扩张区域；环境终止仍保留原0.1m容忍。道路外侵入为最多0.1m间隔车身轮廓采样的最大外距，不伪称精确连续穿透求解。`native_clearance` 只是原MPPI的道路接触盒SAT诊断，不代表所有障碍物距离。

独立几何风险定义为道路项与最近actor项之和：`exp(-max(c,0)/ego_width)+max(-c,0)/ego_width`；缺少actor时不添加actor项，间距字段为null。Reference与Execution在同一个post时间、同一组真实actors上评价。它不是新的规划代价或安全证书。

加速度来自真实世界速度差分，按区间中间航向投影到车辆纵横轴；jerk来自连续区间加速度差分，首个jerk为null。没有平滑或修改实际轨迹。

固定参考实验预注册：前50张地图、决策步50/150/250，共150个计划起点。提前终止/技术短测未覆盖起点会写入coverage，不能删除或补造。通过reset、真实动作前缀和相同策略调用重建，严格核验目标观测、车辆/交通/RNG、私有采样器及原参考哈希。局部窗口不再调用SAC改变参考，主要5步、附加10步；保存各自有效步数及共同有效时域统计，保留提前失败。

`origin_categories.csv`按预先固定的几何阈值给所有可用起点标注直道/弯道、障碍物、边界、窄通道及原物理风险触发区域；只使用Baseline起点信息，不按MPPI收益挑选。`fixed_reference_statistics.json`先计算同起点共同有效窗口的差值，再按地图平均并做场景聚类bootstrap；正式覆盖是否达到100起点和30地图会显式记录，不补造提前终止的状态。

原Tracker是对固定路径及真实车辆状态的无记忆反馈函数。固定分支用它生成当前名义控制；MPPI未来参数载体仍复用原action adapter，只将首控制替换为此真实Tracker命令，使两组首动作比较具有相同参考与真实当前状态。原反馈推演、采样和选择未变，生产代码未改。

## Exp5：未知执行扰动

| 类型 | Nominal | Mild | Moderate | Severe |
|---|---:|---:|---:|---:|
| Steering gain loss | 0 | 0.05 | 0.10 | 0.20 |
| Steering Gaussian noise std | 0 | 0.02 | 0.05 | 0.10 |
| Steering delay steps | 0 | 1 | 2 | 3 |

扰动只在规划后、真实 `env.step` 前施加，纵向量保持不变。增益为 `(1-severity)*steer`；噪声为 `steer+sigma*z`；延迟采用中性转向初始化FIFO。全动作裁剪到合法范围，记录饱和及实际偏移。私有 `SeedSequence(scenario,test_seed,noise_repeat_seed)` 不污染环境/Torch/MPPI RNG；两方法、不同噪声等级共享标准正态样本。

不提前将扰动参数或未来噪声交给MPPI。规划器只能通过原观测及车辆实际上一动作感知执行结果。

单个固定噪声种子对应 **2000个完整回合**（200无扰动＋1800扰动），另加固定参考局部分支及其前缀重建。三个噪声种子将完整回合数增加到3200；不重复无扰动。三种扰动单独测试，不做全排列。

## 复用 A 并运行保留版 Hybrid B

`--reuse-a` 从已完成的旧实验读取 A 的回合和固定参考分支。启动时核对场景、推理环境、权重和有效配置，按旧 A 的初始哈希复核 MetaDrive 重置。固定参考只重放到原起点来重建状态，旧 A 的后续轨迹直接用于配对。

```bash
cd /home/kzb/kzb_code/tdmpc2/mpr_mpc_v2
set -o pipefail
old="$PWD/Experiments/results/paper_experiments/formal_20261130_184053"
out="$PWD/Experiments/results/paper_experiments/formal_hybrid_20261202"
mkdir -p "$out"

bash Experiments/run.sh --experiment all \
  --methods A_lattice_sac B_mpr_mpc_retained_hybrid \
  --reuse-a "$old" --scenario-file "$old/scenarios.json" --scenario-count 100 \
  --perturbations gain noise delay --severity-levels nominal mild moderate severe \
  --noise-seeds 1 --jobs 1 --resume --output-dir "$out" 2>&1 | tee -a "$out/run.log"
```

使用同一命令继续运行。保留 A 数据源目录和运行期间的配置，以便复用原始记录和继续评测。最终图表与配对统计写入新目录。

## 正式运行（不会自动启动）

```bash
(
set -euo pipefail
cd /home/kzb/kzb_code/tdmpc2/mpr_mpc_v2
out="$PWD/Experiments/results/paper_experiments/formal_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$out"
printf '%s\n' "$out" > Experiments/results/paper_experiments/latest_run.txt
bash Experiments/run.sh \
  --experiment all \
  --methods A_lattice_sac B_mpr_mpc_lambda0p5_q \
  --scenario-file scenarios/selected100.json --scenario-count 100 \
  --perturbations gain noise delay \
  --severity-levels nominal mild moderate severe \
  --noise-seeds 1 --jobs 1 --resume \
  --output-dir "$out" 2>&1 | tee -a "$out/run.log"
)
```

同代码、同协议断点续跑：

```bash
cd /home/kzb/kzb_code/tdmpc2/mpr_mpc_v2
out="$(cat Experiments/results/paper_experiments/latest_run.txt)"
set -o pipefail
bash Experiments/run.sh --experiment all \
  --methods A_lattice_sac B_mpr_mpc_lambda0p5_q \
  --scenario-file scenarios/selected100.json --scenario-count 100 \
  --perturbations gain noise delay --severity-levels nominal mild moderate severe \
  --noise-seeds 1 --jobs 1 --resume --output-dir "$out" \
  2>&1 | tee -a "$out/run.log"
```

只分析/重新绘图，不重跑仿真：

```bash
cd /home/kzb/kzb_code/tdmpc2/mpr_mpc_v2
out="$(cat Experiments/results/paper_experiments/latest_run.txt)"
bash Experiments/run.sh --plot-only --output-dir "$out"
```

两个场景的技术短测（各条件60步，不报告正式成功率）：

```bash
bash Experiments/run.sh --experiment all --scenario-count 2 --smoke --jobs 1 \
  --output-dir Experiments/results/paper_experiments/technical_new
```

`--experiment exp2` 只运行无扰动及固定参考；`--experiment exp5` 运行无扰动与扰动。合并的正式实验应使用 `all`，确保无扰动只采集一次。`--skip-fixed-reference` 仅用于明确的接口检查，不可宣称完成Exp2-B。

独立测试入口：提供预先冻结、未用于开发的JSON场景列表，用 `--scenario-file <file> --scenario-count <N>`。本轮旧100场景已多次用于算法开发，只能称为回归与机制分析，不能称为新独立泛化验证。

## 统计与绘图原则

场景是bootstrap重采样单位（2000次、固定种子）；同图多个origin/噪声重复不能当独立地图。主二元比较输出配对成功/失败转移、Exact McNemar及Holm校正。次要指标区间标注探索性，不把逐步样本数量当统计样本量。

鲁棒性同时报告绝对性能、各方法相对自身nominal的百分点退化、retention、方法间退化差异（Robustness Gain）以及分扰动类型的normalized retention AUC；缺少完整等级或P0=0时AUC/retention为不可用。

Figures1–11使用实际位置、真实地图和同时间动态actors，统一蓝红配色；Figure1覆盖所有可用配对场景，论文案例遵循预注册结果分层规则并保留失败/退化案例。任何早停或缺数据在图/报告中明确标记，原始数据可离线重画。技术/小样本图带水印，不将其作为论文正式统计结论。

碰撞/越界由真实环境事件确认；几何风险增量只是观察性指标。不能仅凭预测代价改善将失败归因于跟踪误差，无法确定的因果类别保留Unclassified。规划计时与观测/日志开销区分，非实时仿真不意味着满足100ms实时控制要求。

`exp2/intervention_episodes.csv`与`intervention_summary.json`分别统计所有控制步和活跃搜索步，包含WM噪声保护后的有效更新、权重/均值/方差变化、转向修正绝对量、预测接触风险及实际执行质量。活跃步不存在时保持null，不伪造零改善。局部MPPI计时在Coordinator覆盖同名全规划计时前保存，二者单独报告。`--jobs 2`的时延包含并行GPU/CPU竞争；严格实时性结论需要另在空闲设备上以`--jobs 1`测量。

上面的正式命令使用`--jobs 1`，便于在空闲设备上取得可解释的规划时延；若优先考虑实验吞吐，可从新目录使用`--jobs 2`。并发数属于实验协议，不能在同一目录续跑时改变并发数后混合解释时延。

并行任务使用独立临时文件原子发布结果；任务报错会停止提交新条件，保留已完成的有效回合。续跑要求代码、模型、配置和采集协议完全一致。重新绘图只使用已保存数据，不修改回合或运行仿真。

每个新子进程显式设置原 `wm_elite_mppi/run_suite.py` 使用的 `torch.set_float32_matmul_precision('high')` 和单CPU线程；Torch的此项设置不会被新启动的Python进程继承。精度与线程数会写入manifest及runtime JSON，不能仅核对checkpoint后就宣称推理过程相同。控制前也会将实际道路及车辆/障碍物尺寸、位置的几何哈希与preflight比较，不匹配立即停止。
