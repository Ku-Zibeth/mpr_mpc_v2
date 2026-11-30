# 世界模型辅助物理 Top-8 精英评价

这是独立实验目录。保留版 `planning/`、`profiles/selected.yaml`、WM/SAC 权重和训练流程不变；原来的 `bash scripts/evaluate_selected.sh` 继续使用原算法。

## 算法边界

`WMEliteMPPI` 继承现有 `LocalMPPI`，不复制采样、风险触发、物理代价和最终选择流程。代理只保留 `tracking_evaluator.evaluate()` 已经计算的结果。

每轮物理模型评价65条候选，仅按物理评分选 Top-8，然后将这8条的 **5步 `applied_actions`** 批量送入冻结 WM。复用当步 `context.latent`，不重新编码观测。默认只累计解码奖励，终止掩码与已有 evaluator 一致：

\[
G_i=\sum_{k=0}^{4}\gamma^k(1-d_{i,k})\hat r_{i,k},\quad
\ell_i=\beta(S_i-\max_j S_j)+\lambda\frac{G_i-\bar G}{\operatorname{std}(G)},\quad
w_i=\operatorname{softmax}(\ell)_i.
\]

当前保留版使用 inverse temperature，因此 \(\beta=0.5\)。只改变精英权重，用原始精英**采样参数**更新 Mean/Std；不使用反馈动作更新采样分布。64高斯样本＋1基准、8精英、4迭代、AR(1)、±0.08转向范围和不直接搜索油门等设定都继承原版。

归一化门槛在 `config.yaml` 明确给出：`max(0.01, 0.001 * mean(abs(G)))`。仅当当前8条的总体标准差高于此门槛才进行标准化，避免无限放大小差异。它是保守噪声保护，不是经独立数据校准的排序可靠性证明。λ=0、分数无效或差异过小时，直接使用原物理权重；不重新选 Top-8。

完整回报实验仅额外增加 \(\gamma^5(1-d_{i,5})Q(z_{i,5},\mu_{\rm TD-MPC2}(z_{i,5}))\)。复用已有 evaluator 的确定性 Actor 均值及全部 Q 成员均值；保护 unused policy sample 的 Torch RNG。这是 TD-MPC2 延续价值对照，不能解释成已验证的 Lattice+SAC 延续价值。短期奖励组不调用 Q。任何组都不增加 WM Cost、风险审批、Recovery 或新网络。

最终仍由原物理代价比较 SAC Baseline、Mean、Best Sample，且仅在超过原基准阈值时替换。WM 不进入最终候选评分。

## 默认实验组

所有组均为 **Lattice＋原Residual SAC＋Tracking MPPI**，这里的 A 是旧四组中的 D。

| 组 | λ | WM 评分 |
|---|---:|---|
| A_tracking_lambda0 | 0 | 原物理权重；完全不调用 WM 精英评分 |
| B_reward_lambda0p25 | 0.25 | 5步折扣奖励 |
| B_reward_lambda0p5 | 0.5 | 5步折扣奖励 |
| B_reward_lambda1 | 1.0 | 5步折扣奖励 |
| C_full_return_lambda0p5 | 0.5 | 5步折扣奖励＋终端Q，仅作对照 |

复用原100场景、seed=20261127、density=0.075、accident_prob=0.8、越界容忍0.1m、原生终止条件。严格成功=到达且全程无碰撞。使用原本地 `models/wm200k_rl300k.pt`，不训练或保存模型。

## 正式100场景命令（共500回合）

```bash
(
set -euo pipefail
cd /home/kzb/kzb_code/tdmpc2/mpr_mpc_v2
out="$PWD/logs/benchmark/wm_elite_fixed100_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$out"
printf 'WM辅助精英评价：5组×100回合\n结果目录：%s\n' "$out"
bash wm_elite_mppi/run.sh \
  --split regression \
  --weights 0.25 0.5 1.0 \
  --full-return-weight 0.5 \
  --shadow-every 20 \
  --output-dir "$out" \
  2>&1 | tee -a "$out/run.log"
)
```

同代码、同参数、同输出目录可续跑，已完成回合自动跳过。代码、权重或协议发生变化时拒绝混跑。`--no-full-return` 可省去C组。未自动启动这500回合，也不自动commit/push。

每20步额外执行一次**相同真实状态、相同采样种子**的原物理规划，仅作离线动作对照，不执行其动作。它在 `agent.act()` 原规划计时完成后执行，因此 `planning_*` 是实际算法的规划时间，`mean_shadow_audit_ms` 单独记录额外审计开销，`mean_planning_including_shadow_ms` 包括该开销。`--shadow-every 0` 可关闭，但此时相对原MPPI的动作变化率为null，不伪造为0。

## 输出与统计

- `manifest.json`、各组 `config_*.yaml`：权重/代码哈希、配置和固定协议。
- `episodes.csv`、`summary.csv/json`：严格成功、碰撞、越界、路线完成率、回报、安全成本、速度、规划P50/P95/P99。
- `paired_comparisons.csv`：各组减A的场景配对bootstrap95%区间，以及同λ下C减B的终端Q对照。
- `failures/all_failed_seeds.json`、各组失败CSV、`failure_analysis.csv`：失败种子、失败与碰撞/越界重叠、相对A退化场景。
- `telemetry/<组>/<场景>.jsonl`：每步延迟、WM调用数、精英权重L1差、Mean/Std更新差、动作变化。活跃搜索步的条件均值另存于summary，避免大量无需MPPI的步数稀释结果。
- `groups/<组>/steps/`：各组独立的原评测逐步日志，包含每轮Top-8索引、物理/联合权重与WM分数，不保存全部候选张量。
- `completed/`：原子保存已完成回合，支持中断续跑。

`action_change_rate_vs_sac` 是相对SAC首动作；`action_change_rate_vs_original` 是审计采样步相对原Tracking MPPI；两者不可混淆。后者同时报告样本量和仅活跃搜索时的变化率。

## 数据划分

原100场景已被多轮查看，仅作为回归集，不能再次宣称是独立验证。需要参数开发时用预注册且与原测试/训练不重叠的8张地图：

```bash
bash wm_elite_mppi/run.sh --split development --weights 0.25 0.5 1.0 \
  --full-return-weight 0.5 --shadow-every 20 \
  --output-dir logs/benchmark/wm_elite_development_v1
```

这些地图只供开发，不自动充当最终独立验证；不得看过原100结果后选择λ，再用同一100场宣称泛化改善。默认配置和任何在线控制器均不因实验结果自动变更。

## 验证

```bash
/home/kzb/anaconda3/envs/tdmpc2/bin/python -m pytest -q tests env/tests wm_elite_mppi/tests
```

已完成119项测试及少量真实闭环技术短测，详见 `IMPLEMENTATION_REPORT.md` 和 `results/active_smoke.json`。短测截断回合不用于成功率统计。
