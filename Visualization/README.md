# 六种方法的固定100场景双视角GIF

| 文件夹 | 方法 | 对应的原结果 |
|---|---|---|
| `TDMPC2/` | 原版TD-MPC2 | 严格成功67% |
| `A_lattice/` | Lattice | 75% |
| `B_lattice_sac/` | Lattice＋SAC | 81% |
| `C_lattice_mppi/` | Lattice＋原Tracking MPPI | 73% |
| `D_lattice_sac_mppi/` | Lattice＋SAC＋原Tracking MPPI | 90% |
| `E_wm_elite_mppi/` | Lattice＋SAC＋WM辅助Tracking MPPI，短期奖励λ=0.5 | 89% |

每组同一固定100场景，最终共600个GIF。所有方法沿用seed=20261127、density=0.075、accident_prob=0.8、越界容忍0.1m和原生终止条件。状态观测仍为259维，SAC状态535维不变，图像仅用于录像。

GIF为1280×704，左侧主相机跟随主车，右侧BEV车头朝上；每2个0.1秒控制周期保存一帧，约5FPS、实时播放，最后一帧停留1.5秒。文件名如 `001_seed2054521_success.gif` 或 `_failure.gif`。严格成功仍要求到达且全程无碰撞。

画面包括场景、步数、仿真时间、速度、路线完成度、累计回报/安全成本、方向/油门、整回合碰撞/越界、结束原因和轨迹图例。黄色Lattice、红色SAC、青色MPPI预测；仅显示方法实际启用的模块。青线可能是被保留的基准轨迹，是否有优化不单凭轨迹颜色判断。

## 执行与证据

A/B/C/D/E重新执行冻结策略。原版TD-MPC2使用此前100回合保存的完整逐步原模型控制序列，在真实MetaDrive同初始状态下严格重放，逐步校验奖励、路线进度和终止时刻；不是插值或视频合成，也不算新的独立闭环算法评测。其模型SHA和原评测记录写入该组manifest。

每个场景开始前核对观测、主车、交通和RNG哈希。每组 `scene_<seed>.json` 记录实际结果及与原测试的对照，`index.csv` 为完整索引，`progress.json` 为进度，`.steps.jsonl` 保存实际逐步执行记录。出现对照差异会写入 `reference_matches=false`，不篡改结果。完整GIF经Pillow校验尺寸和帧数后才生成完成记录；`.partial.gif` 不是完成的视频。

没有复制或修改训练好的权重。每组 `config.yaml`、`environment.yaml` 和 `manifest.json` 保存有效配置、源码/权重指纹；模型继续从原位置只读加载。GIF和运行日志不纳入Git。

## 进度

```bash
cd /home/kzb/kzb_code/tdmpc2/mpr_mpc_v2
python Visualization/status.py
tail -f Visualization/manager.log
```

批量任务最多2个并行进程，按每组5场景一批轮转，避免某组长期没有输出，并定期释放渲染上下文。每组完成100个场景后不再重复生成。

任务停止后可在相同代码与配置下续跑：

```bash
cd /home/kzb/kzb_code/tdmpc2/mpr_mpc_v2
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 SDL_VIDEODRIVER=dummy DISPLAY=:1 \
/home/kzb/anaconda3/envs/tdmpc2/bin/python -u Visualization/run_all.py \
  --jobs 2 --batch-size 5 --e-weight 0.5 \
  2>&1 | tee -a Visualization/manager.log
```

当前任务已经运行时不要再次启动同一目录；目录锁会拒绝重复任务。不同E配置不可混放。原版GIF和测试CSV不会被覆盖。
