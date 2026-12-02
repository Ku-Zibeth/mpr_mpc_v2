# 实验三：物理、短期 Reward 与终端 Q 的联合评分

## 定向融合历史结果

Hybrid4 未通过开发门槛，源代码与逐步候选分支已移出项目目录。
保留 [定向融合报告](../../logs/exp3/targeted_fusion_20261201/REPORT.md)、汇总和图表供复查。保留的混合控制器是下文的 R025。

## 上一轮权重实验

在原 Tracking MPPI 的物理 Top-8 上更新精英权重，最后也用同一个目标比较 SAC 基准、加权均值及物理最佳样本。冻结的 WM 使用反馈推演产生的实际控制，分别输出五步折扣 Reward 和折扣终端 Q。

设 P 为负物理代价，R 为 WM 五步折扣 Reward，Q 为折扣后终端 Q。下标 0 对应 SAC 基准。评分为

`J = P + sP * [wR * clip((R-R0)/sR, -2, 2) + wQ * clip((Q-Q0)/sQ, -2, 2)]`

因此归一化后的权重为 `1:wR:wQ`。固定尺度由旧开发集精英分量的标准差中位数确定，最小为 0.01。精英更新沿用原始温度，WM 分数失效时回到物理评价。不启用 WM Cost。原风险触发、搜索预算、物理候选预选和舵角限制沿用原配置。

用 20 张开发地图的已标记候选筛选 8 组权重。按真实五步收益选出 Reward-only 和 Reward+Q 各一组，在开发集固定参考试验后锁定一组。新地图用相同场景、环境状态和随机种子跑 Physical MPPI 和锁定方案的完整回合，并重复同参考 1 秒的执行对照。成功率口径为到达终点且全程无碰撞。所有结果按地图配对。

从仓库根目录启动或续跑。原实验数据应保存在 `logs/exp3/cross_space_20261130`，权重应保存在 `models/wm200k_rl300k.pt`。

```bash
set -o pipefail
out="$PWD/logs/exp3/joint_weights_sweep_20261201"
mkdir -p "$out"
MUJOCO_GL=egl /home/kzb/anaconda3/envs/tdmpc2/bin/python -u \
  Experiments/exp3_weight_search/run.py --output-dir "$out" 2>&1 | tee -a "$out/run.log"
```

输出 `offline_screen.json`、`locked_weight.json`、`closed_episodes.csv`、`closed_statistics.json`、`confirmation_fixed_reference_pairs.csv`，以及对应逐步记录。读取已有结果生成报告：

```bash
python Experiments/exp3_weight_search/report.py "$out"
```

开发集完成并写入 `locked_weight.json` 后，可用独立仿真进程续跑新图。该入口使用同一个实验目录和锁，按地图恢复结果。

```bash
MUJOCO_GL=egl /home/kzb/anaconda3/envs/tdmpc2/bin/python -u \
  Experiments/exp3_weight_search/parallel_confirm.py "$out" --jobs 3 \
  2>&1 | tee -a "$out/confirmation.log"
```
