# 论文补充实验：实现与验证记录（2026-11-30）

已新增独立 `Experiments/`，实现 Exp2-A完整闭环、Exp2-B冻结参考真实配对分支及Exp5三种执行扰动。未训练网络，未修改原WM/SAC、Lattice、Tracking MPPI、环境Reward/Cost/终止规则、权重或 `profiles/selected.yaml`，未commit/push。

当前HEAD：`9055d88507c1dbb3e6c9b29646bf89b44aeeb486`。模型：`models/wm200k_rl300k.pt`，SHA256：`4d0f1d43749794d1d1c28533309cbe75bc3712d25a92936ca7b477c30014810a`。

## 代码与协议

- `common/model_factory.py`：复用原工厂/评测栈，校验259/535维与原64+1/8/4/5步预算；Ours显式使用WM weight=0.5、terminal Q=true。
- `common/geometry_metrics.py`、`telemetry.py`：真实世界XY、真实尺寸车身/交通锥、未扩张路线道路几何、局部连续投影、同时间Reference/Execution风险、对齐的速度/加速度/jerk。原生事件与几何暴露分开记录。
- `exp2_execution_gap/`：完整闭环；预注册前50地图×50/150/250步共150个起点槽位；真实动作前缀和策略调用重建；严格验证观测、车/交通/RNG、策略历史和同一参考哈希；5步主要、10步附加窗口。提前终止与不足覆盖不补造、不静默删除。
- `exp5_robustness/perturbation_wrapper.py`：只在规划后、env.step前扰动steering；固定增益/噪声/延迟等级，私有配对随机流，中性转向FIFO，纵向不变。未来扰动不提供给规划器。
- `common/statistics.py`：地图聚类2000次bootstrap、Exact McNemar/Holm、固定参考共同有效窗口配对、各自nominal退化/retention/分类型AUC、失败转移与Unclassified。额外提供全部步/活跃搜索步的机制统计。
- `plotting/`：真实地图和实际位姿，Figure1–11，PDF/SVG/600dpi PNG及绘图数据；支持完全离线重画。采集代码与离线分析代码SHA分别记录。
- `run_suite.py`：0级不变性、初始道路/车辆/障碍物几何哈希检查、输出隔离、并行日志、原子发布、协议一致的续跑；并发数也写入协议，避免混合不同资源竞争下的时延。

## 测试与技术验证

命令：

```bash
/home/kzb/anaconda3/envs/tdmpc2/bin/python -m pytest -q tests wm_elite_mppi/tests Experiments/tests
```

**135 passed**：保留116项原有测试，新增19项实验回归覆盖；最后完整运行耗时10.05秒。包括0扰动与RNG、噪声配对/方差、FIFO、真实OBB/锥/道路距离、连续投影、时间/角度对齐、加速度/jerk、地图聚类、原子并行写入及子进程推理精度。

最终技术短测：2地图（2054521、2001333）×2方法×60步，共4个技术回合、240个控制周期。全部通过初始状态及几何核验；两张地图的Baseline动作/reward与原入口完全一致，Ours与历史短测记录一致。两个第50步固定参考起点均完成两组各10步真实执行，其余4个150/250步起点因60步技术截断明确标为不可用。技术截断不作正式任务失败率或成功率估计。

真实续跑验证：4个回合均被SKIP，16个原始/完成记录文件SHA保持不变；改变jobs的续跑请求被明确拒绝。没有再次采集已完成的控制轨迹。

## 预注册小样本完整回合

固定选择场景列表第一张地图2054521，不根据性能挑选。两种方法×10个条件，**20个自然终止完整回合、7590步**。三类扰动的各等级均实际执行；每步实际动作与命令/扰动公式一致，纵向未被人为改变，噪声在两方法和等级间配对。全部20个回合在本地图严格成功、无碰撞/越界；这是单地图流程验证，**不能据此宣称100%总体成功率、鲁棒性改善或独立泛化**。

| Nominal方法 | 步数 | 横向RMSE m | Heading RMSE deg | 最小Body间距 m | 横向Jerk RMS m/s³ | 局部MPPI P95 ms | 完整规划 P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| A_lattice_sac | 379 | 0.00219 | 3.18265 | 0.39844 | 10.98883 | NA | 87.66049 |
| B_mpr_mpc_lambda0p5_q | 380 | 0.00239 | 3.24156 | 0.45929 | 11.90306 | 60.46470 | 130.31658 |

Baseline完整379步动作/reward与原Visualization逐步记录完全一致，误差为0。Ours与原WM完整回报评测中该地图的46个已记录控制点全部一致，最大动作误差为0；未将稀疏日志冒充完整380步历史逐步核对。

Ours nominal的25个活跃搜索步实际调用了800条WM精英评价（每活跃步4×8），非活跃步WM精英调用为0；weight=0.5与terminal Q=true已逐步核验。有效联合权重更新还受原分数噪声保护，调用WM不等于每轮必然改变权重；全部/活跃步分别报告。

三个固定参考起点50/150/250均严格重建成功，共6个真实分支、60个局部执行步；主要0.5秒、附加1秒指标均已保存。0.5秒共同窗口Ours-Baseline的地图平均差：横向RMSE +0.00925m、Heading RMSE +0.18105deg、最小Body间距 +0.00966m、实际Risk Gap −0.00715、横向Jerk RMS +1.50439m/s³。该单地图样本出现安全间距与平滑/跟踪指标的不同方向变化，不能解释为全面改善；bootstrap在一张地图上退化，不提供总体显著性证据。正式覆盖≥100有效起点/≥30地图尚未达到，需要正式实验确认。

Pilot为两个并行进程，存在资源竞争。Nominal完整MPR-MPC P95约130.32ms，**没有达到100ms参考周期**；局部MPPI约60.46ms不能代替完整规划耗时。正式命令默认单任务，在空闲设备上测量；仍需使用全部场景的真实P50/P95/P99判断，不承诺实时性。

## 图片、数据与复现

- [完整pilot报告](../logs/paper_experiments/validated_20261130/FINAL_REPORT.md)：20回合完整表、固定参考差值、干预机制、退化/retention/AUC、配对检验及完整/局部时延。
- [Pilot原始核验](../logs/paper_experiments/validated_20261130/verification.json)、[技术/续跑核验](../logs/paper_experiments/technical_final_20261130/verification.json)。
- [Figure1–11清单](../logs/paper_experiments/validated_20261130/figure_manifest.json)：13组图、39个文件；PDF均由pdfinfo实际打开，SVG完成XML解析，PNG完成PIL校验并核验600dpi。技术短测另有13组图。
- [固定参考Figure2示例](../logs/paper_experiments/validated_20261130/exp2/figures/figure2_origin_2054521_250.png)、[实际干预Figure5](../logs/paper_experiments/validated_20261130/exp2/figures/figure5_intervention.png)。
- 原始每步压缩JSONL、实际轨迹NPZ、真实地图几何、配置和绘图数据保存在各自run目录中；无从GIF推导位置或人工修饰轨迹。
- [README](README.md)提供正式2000回合、原协议断点续跑、仅重新绘图、两地图技术验证及独立场景入口的完整命令。正式2000回合没有自动启动。

## 发现并修复的实验工程问题

1. 同方法并行任务发布runtime事实时，公共`.tmp`文件名存在竞争：已改为同目录唯一临时文件+原子替换，并新增并行写入回归测试；单个任务失败会停止安排后续条件。
2. 新Python子进程不会继承主进程Torch推理精度；原WM elite入口使用high，默认highest会改变活跃WM搜索结果。已对所有进程显式对齐high及单CPU线程，并写入metadata。对齐后完整回合的46个原WM日志控制点恢复为零误差。此修改恢复原入口语义，不是新的算法或参数选择。
3. 原Coordinator会用完整规划时间覆盖同名MPPI字段：实验包装器只读保存覆盖前的局部时间，完整外部agent.act时间单独测量，未更改动作。

早期工程目录`technical_20261130`、`pilot_20261130`、`pilot_final_20261130`移至项目同级归档，不混入正式统计；中断原因见归档中的 EXCLUDED 说明。最终有效完整pilot为`validated_20261130`，最终两地图短测与续跑为`technical_final_20261130`。后续仅补充并发metadata及图表/报告，未重写完整pilot的控制结果；其采集manifest保留当时SHA，figure manifest记录重画的分析代码SHA。

## 尚不能支持的结论

未运行正式100场景×两方法×10条件，不能报告正式2000回合成功率、事故率或鲁棒性优势。单地图pilot未出现失败，不能完成有代表性的失败因果分析；正式结果若无法确定原因，必须保留Unclassified。

路线道路间距为实际未扩张路线区域；道路外穿透值为≤0.1m轮廓采样近似，OBB为平面车身近似，不是三维接触或连续安全保证。TTC来自现有环境风险字段，缺失/无可用值保持null。原生事故与实际几何暴露不等同；不能仅凭预测代价下降认定跟踪导致失败。

原100场景已用于开发，正式运行仍应称固定场景回归及机制分析。独立泛化需要预先冻结的新场景列表，不能按本轮结果挑选。没有依据pilot结果改变算法、扰动等级或选择更有利地图。
