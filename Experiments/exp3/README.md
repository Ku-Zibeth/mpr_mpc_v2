# Experiment 3: Cross-Space Predictive Value Coordination

源码现位于 `Experiments/exp3/`，实验解释见[EXPERIMENT_GUIDE.md](EXPERIMENT_GUIDE.md)。历史数据位置 `logs/exp3/cross_space_20261130/` 不变。迁移只更新包导入、入口和源码路径，没有改变评分、采样或控制行为。历史manifest保留迁移前的路径相关SHA；读取、统计、绘图可直接进行，使用迁移后源码新增采集应指定新的输出目录，不能将其冒充旧采集代码完全相同。迁移记录在 `audit/relocation_20261201.json`。

后续的两层机制实验见[mechanism_followup/README.md](mechanism_followup/README.md)：物理近分候选的真实收益辨识，以及相同上层参考下的跟踪/舒适/风险/收益。原来预留的30张验证地图已用于本轮机制确认，另有种子范围7400000–7499999内的30张全新地图用于单一跟踪主指标复核；不能再将这些地图称为未使用验证集。旧报告保留原实验当时的状态，不覆盖历史记录。

独立opt-in实验，不修改生产代码、原WM/SAC、Lattice、Tracker、profile或已有模型。固定64+1候选、8精英、4迭代、AR(1)、±0.08转向、5步物理时域与原风险触发器。原Physical、lambda=.5完整Q、lambda=.5 Reward-only是固定对照。

先读取`INITIAL_AUDIT.md`。20开发、30验证、100测试地图及原100回归地图在结果产生前注册于`splits/`和run目录。checkpoint的训练范围10000–11999会被排除，已登记的历史场景也排除；删除或未登记历史不能证明不存在，所以独立性结论限于可审计记录。

开发源轨迹来自Physical完整驾驶。预注册普通步25/75/125/175/225、最早风险步间隔25、每图最多6个风险起点；不按WM分歧或实际收益挑选。至少100个决策状态；地图轮转固定60个风险起点真实标注。保存所有四轮Top8，但真实标签预先只标第一轮，不能把后续轮预测当真实排序。原始参数与反馈applied_actions分别记录。

真实标签A是5步实际反馈执行（原Tracker+采样转向offset），之后相同固定Tracker延续至10步；不是预测动作的开环重放。标签B只注入首动作，之后由相同冻结Lattice+SAC+Physical MPPI按各自真实状态逐步重规划，记录5/10/20步。原生提前终止及其奖励保留，不补造未来状态。

恢复通过同场景reset和实际动作前缀重放，恢复已保存的功能性控制器历史、Torch/Numpy/Python RNG、私有CEM sampler和TD前序均值，再严格核验观测/车辆/交通/RNG/历史、重新生成的参考和原Physical动作。无递归latent历史；WM/SAC是feed-forward。依赖地图对象ID的纯几何cache清空重建，不拷贝旧对象ID。每个worker首起点还进行完整策略调用的慢路径重放，验证与捕获历史恢复等价。任何检查失败记录错误并停止，不放宽阈值。

在线计时不包含候选审计：额外审计在原计划完成之后，用同起点、同私有随机数的影子规划器复现；必须与真实源动作完全一致且不改变全局RNG。世界模型分析包括解码Reward、终止mask、Q各成员、ensemble分歧、精英权重/Mean/Std及最终动作影响。10步仅是离线诊断：前5步使用候选offset，后5步采用所有候选相同的固定参考Tracker反馈规则，不重复末动作、不补零控制、不修改在线5步时域。

新增评分`L=beta*(S-Smax)+lambda_eff*clip((V-Vref)/sV,-2,2)`。固定尺度和误差下界只由开发真实标签确定。Adaptive使用`lambda_eff=.5*clip((std(V)-floor)/sV,0,1)`及`exp(-(J-Jbest)/tau)`物理接近性。原噪声下界不降低。未验证、无效、小差异精确退回物理权重。公共减去Vref不是新排序算法。

只在实际候选排序（map-cluster5000次CI）及Top1 regret通过固定门槛后推进H1/H2闭环；保守Q还要求Q分歧与真实排序错误有证据相关。H3/H4接口具备逐项物理风险准入，但没有真实执行误差支持的容忍尺度时不进入正式候选，避免任意放宽风险。没有候选通过时锁定P0，停止调参；仍按固定方案完成独立负向/机制验证，不宣称Hybrid成功。

验证集安全筛选点估计不允许Crash/OOR/平均Cost增加，要求真实折扣回报改善；+3pp严格成功是预注册工程目标。小样本不能证明严格安全非劣效。锁定后不得再根据测试结果改参数。Selected若等同P0，其结果以明确的算法身份别名复用，不冒充第三个独立trial。

## 启动与续跑

迁移后的新增采集使用新结果目录。以下仅用于复现固定协议；这些场景已产生过结果，不能再次称为全新独立验证。已完成历史结果的读取与重绘命令在后文。

```bash
cd /home/kzb/kzb_code/tdmpc2/mpr_mpc_v2
set -o pipefail
mkdir -p logs/exp3
out="logs/exp3/reproduction_20261201"
bash Experiments/exp3/run.sh --stage all --jobs 2 --resume \
  --output-dir "$out" 2>&1 | tee -a logs/exp3/reproduction_20261201_console.log
```

首次使用新目录可不加`--resume`；后续同代码同配置续跑自动跳过原子完成记录。模型、profile、实验可执行代码SHA和并发数必须一致，运行中不要编辑代码。原Exp2/5若仍运行，不会被停止；两项研究资源竞争记录在`audit/resource_overlap.json`，两者的时延均不能直接解释为无竞争的deadline性能。

```bash
python Experiments/exp3/status.py --output-dir logs/exp3/cross_space_20261130
out="logs/exp3/reproduction_20261201"
bash Experiments/exp3/run.sh --stage diagnosis --resume --output-dir "$out"
bash Experiments/exp3/run.sh --stage selection --resume --output-dir "$out"
bash Experiments/exp3/run.sh --stage exp3a --resume --output-dir "$out"
bash Experiments/exp3/run.sh --stage exp3b --resume --output-dir "$out"
bash Experiments/exp3/run.sh --stage regression --resume --output-dir "$out"
bash Experiments/exp3/run.sh --stage statistics --output-dir logs/exp3/cross_space_20261130
bash Experiments/exp3/run.sh --stage plot --output-dir logs/exp3/cross_space_20261130
```

测试：

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
/home/kzb/anaconda3/envs/tdmpc2/bin/python -m pytest -q \
  tests wm_elite_mppi/tests Experiments/tests Experiments/exp3/tests
```

产物都在`logs/exp3/<run>/`。`candidate.npz`/`origin_state.pt`是实验状态及候选数据，不是新训练权重。地图聚类是统计单位，不把28候选对当独立地图。图由真实保存数据重建，PDF/SVG/600dpi PNG和绘图数据分开保存。结果未完成的图不伪造；`FINAL_REPORT.md`、`status.json`明确区分已完成与待完成部分。

`--stage all`结束后还自动运行独立补充离线分析：5/10步排名、精英物理/WM分歧、最终候选池价值、控制前真实通行进度修正及Physical分支对原轨迹的复现核验。其脚本SHA单独记录，不改变锁定的在线方法。固定ordinary检查点允许靠近机会性风险检查点，所有这些预注册起点均保留；源队列的间距细节另有audit，聚类单位始终为地图。

本轮已于2026-12-01完成。数值结论见[RESULTS_SUMMARY.md](RESULTS_SUMMARY.md)，完整结果在`logs/exp3/cross_space_20261130/`。其中`FINAL_REPORT.md`是详细报告，`figures/`是20张正式论文图，`final_audit/verification.json`记录权重/代码不变、7200个实际回报窗口复算和图表核验。新测试集Physical严格成功90%、原Hybrid89%；Selected按开发门槛保留Physical，验证集30图未消耗。不要把Selected身份复用算作第三个独立算法结果。

仅重建图表和审计（不再运行环境）：

```bash
bash Experiments/exp3/run.sh --stage plot --output-dir logs/exp3/cross_space_20261130
bash Experiments/exp3/diagnosis/effect_checks.sh logs/exp3/cross_space_20261130
bash Experiments/exp3/diagnosis/finalize.sh logs/exp3/cross_space_20261130
```
