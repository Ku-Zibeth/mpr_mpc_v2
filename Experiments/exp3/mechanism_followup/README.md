# Exp3补充：物理相近候选的信息互补与相同上层输入的控制质量

两个层次：在物理近分候选中验证WM的真实收益信息；冻结同一SAC参考，比较Tracker、Physical MPPI、原WM+Q和Reward-only WM MPPI的实际执行。成功率不是本轮的主要指标。

先注册protocol，再分析旧开发/测试数据并补采原来未用的30张验证地图。物理近分阈值仅由开发物理评分的25%分位确定，10%/50%仅为预先固定的敏感性分析。原100测试地图已看过结果，仅作探索，不能再次充当本轮独立验证。

主要1秒控制指标为横向跟踪RMSE、横向jerk RMS、实际几何风险及真实折扣收益；Physical−Tracker、WM+Q−Physical、Reward-only−Physical共12项主检验做Holm校正。全部安全/舒适/效率指标及失败保留；不以单个有利次指标替代主结果。实际几何风险沿用已有真实车身间距定义，不是碰撞概率。

```bash
cd /home/kzb/kzb_code/tdmpc2/mpr_mpc_v2
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
/home/kzb/anaconda3/envs/tdmpc2/bin/python -u \
  Experiments/exp3/mechanism_followup/run.py --stage all \
  --output-dir Experiments/results/exp3/mechanism_followup_20261201
```

同代码同配置重复此命令断点续跑，已完成地图自动跳过。不覆盖旧日志、模型或主线算法。单独`--stage analyze`读取已有数据统计绘图；`--stage prepare`仅预注册。输出目录中的PROTOCOL.md、protocol.json先于新地图结果产生。

报告为REPORT.md，layer1/保存近分候选与真实收益，layer2/保存同参考实际物理/舒适/安全/效率指标，figures/保存PDF/SVG/600dpi PNG。每张新地图只按原生风险触发规则取第一个>=25步的起点，不按结果替换地图。所有真实动作分支均经过原状态/RNG/控制历史一致性验证。

本轮另进行一次独立跟踪复核：第一批30图在多指标校正后没有确认跟踪提升，因此在另一批30张新地图上提前注册“原WM+Q MPPI−Tracker的1秒横向RMSE”为唯一主指标。没有对同一批数据减少检验数，没有改算法参数；其余指标仍完整报告。这一复核检验整体MPPI执行精度，不能单独归因于WM。

```bash
bash Experiments/exp3/mechanism_followup/replicate_tracking.sh \
  Experiments/results/exp3/mechanism_followup_20261201 \
  Experiments/results/exp3/tracking_replication_20261201

# 以下仅重算与绘图，不运行环境。
bash Experiments/exp3/mechanism_followup/supplement.sh \
  Experiments/results/exp3/mechanism_followup_20261201
bash Experiments/exp3/mechanism_followup/finalize.sh \
  Experiments/results/exp3/mechanism_followup_20261201 \
  Experiments/results/exp3/tracking_replication_20261201
```

最终中文说明为`CONCLUSIONS.md`，包括唯一主指标复核、全部取舍、论文英文段落和原始数据位置。旧实验2的143个固定参考起点仅作为回顾性辅助对照，保存在`secondary_exp2_reuse/`，不冒充新图验证。
