"""Summarize saved weight-search runs, including partial progress."""
from pathlib import Path
import argparse
import json


def read(out, name, fallback=None):
    path = out / name
    return json.loads(path.read_text()) if path.exists() else fallback


def interval(value, factor=1.):
    return (f"{value['mean'] * factor:+.5g} "
            f"[{value['ci95_low'] * factor:+.5g}, {value['ci95_high'] * factor:+.5g}]")


def report(out):
    protocol = read(out, 'protocol.json')
    result = read(out, 'offline_screen.json')
    if result is None:
        raise SystemExit('Offline screen has not finished.')
    lines = ['# MPPI 三项联合评分实验', '',
             '同一条评分用于精英加权和最终选择。物理模型筛选 Top-8，最终比较 SAC 基准、'
             '加权均值和物理最佳样本。WM 使用实际反馈控制序列预测五步 Reward 和可选的折扣终端 Q。',
             '', '## 开发集离线筛选', '',
             '| 方案 | 物理:Reward:Q（归一化后） | 近分排序准确率 | 真实五步收益差 [95% CI] |',
             '|---|---:|---:|---:|']
    for name, values in result['summary'].items():
        config = protocol['methods'].get(name, {}).get('joint_objective', {})
        weight = f"1:{config.get('reward_weight', 0):g}:{config.get('q_weight', 0):g}"
        lines.append(f"| {name} | {weight} | {values['near_accuracy']['mean']:.2%} | {interval(values['gain'])} |")
    lines.extend(['', '离线结果来自已记录的候选动作执行，用于挑选权重，完整驾驶表现以新地图闭环为准。',
                  '', '进入固定参考复测的方案为 ' + '、'.join(result['shortlist']) + '。'])
    fixed = read(out, 'development_fixed_reference.json', {})
    if fixed:
        lines.extend(['', '## 开发集同参考配对', '',
                      '| 方案 | 地图 | 横向RMSE差 (cm) | 几何风险差 | 1s真实折扣回报差 |',
                      '|---|---:|---:|---:|---:|'])
        for name, values in fixed.items():
            lines.append(f"| {name} | {values['discounted_return']['maps']} | "
                         f"{interval(values['lateral_error_rms'], 100)} | "
                         f"{interval(values['mean_geometry_risk'])} | {interval(values['discounted_return'])} |")
    lock = read(out, 'locked_weight.json')
    if lock is None:
        lines.extend(['', '开发集复测进行中，权重尚未锁定。'])
    elif lock['method'] is None:
        lines.extend(['', '开发集复测未选出符合条件的权重。'])
    else:
        chosen = lock['method']
        lines.extend(['', f'锁定方案为 **{chosen}**。', '', '```json',
                      json.dumps(lock['options'], indent=2), '```'])
    closed = read(out, 'closed_statistics.json', {})
    local = read(out, 'confirmation_fixed_reference.json', {})
    status = read(out, 'status.json', {})
    if closed and closed['paired']:
        lines.extend(['', '## 新场景完整闭环', '',
                      '| 方案 | 回合 | 严格成功 | 碰撞 | 越界 | 路线完成 | 真实折扣回报 | 每场规划P95均值 (ms) |',
                      '|---|---:|---:|---:|---:|---:|---:|---:|'])
        for name, values in closed['means'].items():
            lines.append(f"| {name} | {values['episodes']} | {values['final_success']:.2%} | "
                         f"{values['episode_crash']:.2%} | {values['episode_out_of_road']:.2%} | "
                         f"{values['final_route_completion']:.2%} | {values['actual_discounted_return']:.4f} | "
                         f"{values['total_planning_p95_ms']:.2f} |")
        pair = closed['paired'][0]
        lines.append(f"\n已配对 {pair['maps']}/{closed['planned_maps']} 张地图，严格成功率差 "
                     f"{100*pair['final_success']:+.2f}pp，95% CI "
                     f"[{100*pair['final_success_ci95_low']:+.2f}, {100*pair['final_success_ci95_high']:+.2f}]pp。")
        if local:
            lines.extend(['', '## 新场景同参考配对（1s）', '',
                          '| 指标 | 联合评分 − 物理 [95% CI] | 地图 |', '|---|---:|---:|'])
            for key, value in local[chosen].items():
                if isinstance(value, dict) and value['mean'] is not None:
                    lines.append(f"| {key} | {interval(value)} | {value['maps']} |")
        if status.get('result') == 'confirmation_complete':
            execution = local.get(chosen, {})
            gains = [field for field, direction in [('lateral_error_rms', -1),
                ('mean_geometry_risk', -1), ('discounted_return', 1)]
                if field in execution and execution[field]['mean'] * direction > 0]
            passes = pair['final_success'] > 0 and pair['episode_crash'] <= 0 and pair['episode_out_of_road'] <= 0 and bool(gains)
            lines.extend(['', ('满足预设的方向性筛选条件，仍需更大规模验证。' if passes else
                               '此组权重未同时达到预设的闭环和局部指标改善条件。')])
    target = out / 'REPORT.md'
    target.write_text('\n'.join(lines) + '\n')
    print(target)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_dir', type=Path)
    report(parser.parse_args().output_dir)
