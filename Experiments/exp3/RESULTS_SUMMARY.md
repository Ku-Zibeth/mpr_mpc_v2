# Experiment 3 — 最终结果（2026-12-01）

本轮已完成实际环境执行、统计、图表与完整性检查。没有训练网络、修改原WM/SAC/Lattice/Tracker、改变默认控制器或提交推送Git。

## 已完成的工作

- 开发集：20张地图完整源回合，179个决策状态；60个固定风险起点完成Top-8真实候选标注。
- 独立测试：100张地图、901个决策状态；100个风险起点来自100张地图，完成Top-8候选的5/10步反馈序列与首动作/公共Physical闭环5/10/20步标注。
- Experiment3-B1：100个同状态首动作配对；B2：100个同参考轨迹闭环配对，全部覆盖0.5/1秒，仅79条参考可靠覆盖2秒，未补造其余21条的2秒结果。
- 完整闭环：Physical100回合、原Hybrid100回合；20个开发源回合另存。
- 历史100场景：复用经checkpoint、profile及有序场景列表SHA匹配的200条历史控制记录；没有把旧结果当新的独立测试。
- 选择阶段：没有评分通过开发集预注册的H1真实排序与regret门槛，所以锁定保留Physical；30张验证地图未消耗。Selected=P0是同一算法的显式别名，不是第三个独立算法实验。
- 20张正式图，每张包含PDF/SVG/600dpi PNG及原始绘图数据；开发集图另保留。

## 独立100地图完整闭环

严格成功定义为到达终点且全程无碰撞。碰撞与越界可能同时发生，不能相加作为独立失败数。

|方案|严格成功|碰撞|越界|路线完成率|回合奖励|实际折扣回报|安全Cost|
|---|---:|---:|---:|---:|---:|---:|---:|
|Physical MPPI|90%|8%|4%|97.68%|347.4960|141.6910|1.3887|
|Original Hybrid (lambda=.5, Reward+Q)|89%|7%|5%|97.30%|344.9838|141.6690|1.4116|
|Selected（保留Physical，同一算法）|90%|8%|4%|97.68%|347.4960|141.6910|1.3887|

Hybrid减Physical的严格成功率差为−1个百分点，场景配对5000次bootstrap95%区间[−5,+2]个百分点；Exact McNemar p=1.0。实际折扣回报差−0.0220，95%区间[−0.8079,+1.0237]。没有完整闭环提升证据，也不能把1个百分点下降解释为已证明的总体退化。

Hybrid挽回地图7330955，但新增失败7305189、7368301，两者均为原生越界终止。具体轨迹与事件保留在sources/test、closed/test/P1及failure_transition.csv；不能仅凭失败类型把原因判为模型预测误差。

## 候选价值机制的实证结果

在独立100个起点的相同首轮Top-8候选池中：

|评分|匹配5步反馈序列的Pair Accuracy|首动作后公共Physical续行2秒的Pair Accuracy|H1 Top-1 Regret|
|---|---|---|---:|
|Physical|52.21% [48.38%,55.87%]|50.33% [47.23%,53.50%]|0.38983|
|WM短期Reward|65.67% [60.17%,70.81%]|51.58% [47.89%,55.39%]|0.30792|
|WM Reward+Q|51.23% [46.11%,56.38%]|49.08% [45.84%,52.42%]|0.45510|
|Original Hybrid评分|51.99% [47.72%,56.19%]|48.70% [45.44%,52.01%]|0.45558|

置信区间以地图聚类；不把28个候选对当28张地图。Reward对匹配5步序列的准确率相对Physical提高13.46个百分点，配对95%区间[7.16,19.61]，但Top-1 regret差的区间仍跨零。对H1目标，Reward准确率增量1.25个百分点[−3.29,5.81]，regret差−0.08191[−0.20856,+0.05878]，均没有可靠改善证据。

开发集中的对应现象同样存在：Reward序列排序65.73%，H1排序51.85%；10步共同Tracker延续提高了匹配序列排序，却未改善H1排序。没有根据测试结果重新选择10步或修改门槛。

开发集240轮Top-8里，Q候选标准差约为短Reward的15倍；原噪声保护仅通过16/240轮（6.67%）。部分WM偏好的最终候选被物理选择排除，但其真实收益优越性未获验证，所以没有放宽保护或最终准入。

## 原Hybrid的真实首动作局部效果

100个起点中22个实际改变了首动作；12个2秒收益为正、10个为负，其余首动作相同的78个样本全部保留为零效果。

|窗口|Hybrid−Physical真实折扣收益|场景聚类95% CI|
|---|---:|---|
|0.5秒|+0.001458|[−0.001029,+0.005621]|
|1秒|+0.010641|[−0.000504,+0.024908]|
|2秒|+0.017000|[+0.003205,+0.033821]|

这是微小但应如实保留的局部正向证据，不可写成“WM完全无效”。安全Cost差−0.000161，95%区间[−0.000568,+0.000072]，不能宣称已证明安全性改善。

固定参考滚动闭环1秒收益差+0.004186，区间[−0.002411,+0.014967]；可靠覆盖2秒的79个起点收益差+0.004233，区间[−0.004801,+0.017127]。没有稳定的连续滚动收益改善证据。

## 计算代价

基于实际保存的在线时间步，Physical40985步、Hybrid40687步；额外离线候选审计和恢复成本不计入。

|方案|完整规划平均|P50|P95|P99|超过100ms比例|
|---|---:|---:|---:|---:|---:|
|Physical|89.11ms|73.83ms|169.94ms|222.38ms|21.90%|
|Original Hybrid|95.82ms|74.18ms|197.35ms|248.61ms|22.25%|

这是全部实际时间步的描述性分位数；原主表/3-B5使用每地图分位数的均值，两种统计不能混用。硬件存在并行worker和已记录的资源竞争，不能将差值完全因果归于WM，也不能宣称满足100ms实时目标。Hybrid每控制步WM推演记录均值5.95ms（未触发时为0）。

## 核验与测试

- 本轮相关测试152项通过（135项原有覆盖+17项新增）；命令见Experiments/exp3/README.md。
- 100/100 Physical H1公共续行分支与原始源轨迹动作、奖励、XY精确一致。
- 7200个候选真实回报窗口重新计算全部一致；动作映射错误0。
- 原模型SHA不变、采集代码SHA不变、Git受跟踪文件修改0；未自动commit/push。
- 20张正式图的SVG可解析、PNG约600dpi、PDF及绘图数据均存在。

## 技术决策

保留Physical MPPI，新增融合仅作为opt-in研究接口，不进入默认部署。实证支持的主要限制是：WM对短控制序列的有效信息尚不能稳定转化为首动作/滚动续行价值；终端Q扩大了分数差异，却未恢复这一排序。保护和最终物理选择确实限制影响，但没有足够证据支持直接放宽。

论文可以报告“共享WM包含可测的短期控制序列收益信息，以及微小H1局部收益”，不能报告“新Hybrid已提升完整驾驶成功率”或“已满足实时性”。唯一建议的下一步是：预注册、独立的新地图上，验证这项小幅H1正收益在连续滚动调用中何时被抵消；不利用本次测试集选参数，不继续扩大评分网络。

## Paper-ready result paragraph

Across 100 preregistered held-out maps, the frozen reward predictor ranked matched five-step feedback sequences with 65.67% pairwise accuracy (scene-cluster 95% CI: 60.17–70.81%), compared with 52.21% for physical scoring. However, the same reward scores did not reliably rank one-action interventions followed by a common replanning policy (51.58%, 95% CI: 47.89–55.39%); adding the TD-MPC2 terminal Q yielded 49.08%. Original Hybrid produced a small positive two-second intervention effect of 0.0170 (95% CI: 0.0032–0.0338), but this did not translate into improved full-episode driving: collision-free success was 89% versus 90% for Physical MPPI, with a paired difference of −1 percentage point (95% CI: −5 to +2). The discounted episode-return difference was −0.0220 (95% CI: −0.8079 to 1.0237). Thus, short-sequence predictive information and local intervention gains do not establish sustained cross-space coordination benefits. No development scorer passed the preregistered deployment gate, so the selected controller remained Physical MPPI. Measured full-planning P95 latencies also exceeded 100 ms under shared-workstation execution.

结果目录：logs/exp3/cross_space_20261130/。详细全表见FINAL_REPORT.md、exp3b_realized_value/*.csv/json、test_ranking、exp3a_ranking/supplement及final_audit；论文图片在figures。
