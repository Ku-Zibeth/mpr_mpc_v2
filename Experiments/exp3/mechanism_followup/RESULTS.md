# 实验三补充结论：预测价值信息与同上层输入控制质量

本轮按两层逻辑执行：物理近分候选的WM真实收益信息；相同SAC参考下不同MPPI的实际执行指标。没有将成功率提升作为必要条件，没有训练网络或修改默认算法。初始新30图先注册12项执行主检验；随后只针对其横向跟踪方向，在另一批全新30图提前注册唯一主指标复核。不是在同一批数据上减少检验数量重新宣布成功。

## 第一层：物理评价接近，WM是否包含真实任务信息？

物理近分阈值是开发集物理logit差的25%分位：0.002161983，未按收益调阈值。新30图中29图存在可评价近分候选对，238个有效候选对。WM Reward排序准确率71.162966 [60.295446, 81.007595]%，相对随机的预注册双侧p=0.00144993。

WM相对物理排序的准确率差为14.698585 [-0.844419, 28.823396]个百分点，区间仍跨零。因此可以支持WM具有任务相关辨识信息，但不能把新30图写成已显著优于物理排序。Reward+Q与H1目标未得到同样稳定的排序支持，全部结果见layer1/。

重要限制：按WM而非物理逐对选择候选的平均真实5步收益差为-0.004871 [-0.014022, 0.001448]。高排序准确率没有同时保证收益幅值改善：多数小差异判断正确，也可能被少数较大错误抵消。因此本轮没有把原始WM排序直接替换成默认在线选择。

## 第二层：相同上层参考，控制执行在哪些方面改善？

初始30图，Physical相对Tracker的1s横向RMSE减少约2.5cm，但12项主检验Holm校正p约0.088，不能按单次未校正结果宣布确认。独立新30图唯一主指标（原WM+Q MPPI−Tracker）为-2.073610 [-3.854726, -0.140253]cm，双侧p=0.0415479，地图数30。

|数据集|Tracker横向RMSE|原Hybrid横向RMSE|均值相对降低|
|---|---:|---:|---:|
|confirmation30|6.697cm|4.211cm|37.13%|
|focused_replication30|7.454cm|5.381cm|27.82%|

该比较评价完整下层MPPI模块相对直接Tracker的局部跟踪精度，不等于WM相对Physical的独立增量收益。后者仍单独列出，不能将Physical的贡献全部归给WM。

## 同时保留的代价和负面结果

|数据集|比较|指标|差值[95%CI]|
|---|---|---|---|
|confirmation30|P1−Tracker|lateral_error_rms|-0.024864 [-0.041405, -0.007125]|
|confirmation30|P1−Tracker|lateral_jerk_rms|8.089758 [6.156535, 10.313843]|
|confirmation30|P1−Tracker|mean_geometry_risk|0.012347 [-0.000349, 0.024425]|
|confirmation30|P1−Tracker|discounted_return|0.076548 [-0.006792, 0.180904]|
|confirmation30|P1−Tracker|body_clearance|0.016927 [-0.010616, 0.055636]|
|confirmation30|P1−Tracker|obstacle_clearance|0.052353 [0.025393, 0.084529]|
|confirmation30|P1−P0|lateral_error_rms|0.000108 [-0.000409, 0.000712]|
|confirmation30|P1−P0|lateral_jerk_rms|0.248320 [-0.007225, 0.549184]|
|confirmation30|P1−P0|mean_geometry_risk|-0.000065 [-0.000315, 0.000109]|
|confirmation30|P1−P0|discounted_return|-0.001035 [-0.007185, 0.004015]|
|confirmation30|P1−P0|body_clearance|-0.000315 [-0.001640, 0.000671]|
|confirmation30|P1−P0|obstacle_clearance|0.000367 [-0.000558, 0.001763]|
|focused_replication30|P1−Tracker|lateral_error_rms|-0.020736 [-0.038547, -0.001403]|
|focused_replication30|P1−Tracker|lateral_jerk_rms|8.495273 [5.242519, 12.411141]|
|focused_replication30|P1−Tracker|mean_geometry_risk|0.001547 [-0.005628, 0.008898]|
|focused_replication30|P1−Tracker|discounted_return|-0.096638 [-0.283128, 0.007529]|
|focused_replication30|P1−Tracker|body_clearance|0.000037 [-0.026994, 0.027749]|
|focused_replication30|P1−Tracker|obstacle_clearance|0.044909 [0.018897, 0.070655]|
|focused_replication30|P1−P0|lateral_error_rms|-0.002575 [-0.007173, 0.000039]|
|focused_replication30|P1−P0|lateral_jerk_rms|2.675539 [0.422622, 6.252227]|
|focused_replication30|P1−P0|mean_geometry_risk|-0.000544 [-0.001807, 0.000163]|
|focused_replication30|P1−P0|discounted_return|-0.008607 [-0.024638, 0.000043]|
|focused_replication30|P1−P0|body_clearance|0.000089 [-0.001326, 0.001251]|
|focused_replication30|P1−P0|obstacle_clearance|-0.008138 [-0.026456, 0.001667]|

jerk和几何风险越低越好，间距和收益越高越好。跟踪改善不能抵消或隐去jerk上升、安全风险不稳定、速度/进度下降和计算开销。障碍物间距是次指标，部分地图没有障碍物而不可估，且远处障碍物间距的小变化不能直接解释成事故风险降低。所有0.5/1/2秒窗口与指标均保留；2秒仅使用参考可靠覆盖的状态。

## 可用于论文的表述边界

独立复核支持：相同上层输入下，下层MPPI能提高局部横向跟踪精度。 WM对物理近分候选具有短序列任务信息，可以作为共享预测价值的机制证据；目前没有证明WM的加入本身稳定提高Physical MPPI的实际控制收益，也没有证明所有安全/舒适/效率指标同时改善。

## English results paragraph

Among physically score-near candidates in a previously unused cohort, the frozen reward model achieved 71.16% pairwise accuracy (scene-cluster 95% CI: 60.30–81.01%) for matched five-step feedback returns. Its accuracy advantage over physical scoring was 14.70 percentage points, with a confidence interval crossing zero. To assess execution separately, we held the upstream SAC reference fixed and compared direct tracking with physical and WM-assisted MPPI. After an initial multiple-endpoint study, a separate cohort preregistered lateral tracking RMSE as the sole primary endpoint. The original Hybrid-minus-Tracker 1s RMSE difference was -2.074 cm (95% CI: -3.855 to -0.140 cm; paired sign-flip p=0.04155). Comfort, clearance, risk and return tradeoffs are reported alongside tracking. These findings distinguish finite-sequence predictive information and execution quality from unproven incremental WM control gains.

## 文件与复现

初始30图原始标签在labels/confirmation，四组固定参考分支在paired/confirmation；独立复核在相邻tracking_replication_20261201目录。protocol.json/PROTOCOL.md记录数据生成前协议与源码SHA；all_cohort_state_verification.csv核对每个起点参考/车辆/执行/回报；tests.log为21项相关测试结果。PDF/SVG/600dpi PNG及绘图数据在figures/、figure_data/。旧实验报告和模型未覆盖。
