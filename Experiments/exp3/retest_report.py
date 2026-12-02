"""Map-paired candidate and driving statistics for the retained MPPI retest."""
from itertools import combinations

import numpy as np
import torch

from Experiments.common.io import atomic_csv, read_steps, save_json
from Experiments.exp3.evaluation.summary import paired
from Experiments.exp3.mechanism_followup.analysis import interval, measured
from Experiments.exp3_weight_search.objective import relative_score
from Experiments.exp3_weight_search.run import load

LOCAL=('lateral_error_rms','heading_error_rms','lateral_jerk_rms','steering_rate_rms',
       'body_clearance','obstacle_clearance','mean_geometry_risk','unsafe_exposure',
       'discounted_return','cost','crash','out_of_road','planning_p95')
CLOSED=('final_success','episode_crash','episode_out_of_road','final_route_completion',
        'actual_discounted_return','return','sum_cost','lateral_error_rms',
        'lateral_jerk_rms','total_planning_p95_ms')


def information(out,cfg):
    candidates=[]; rows=[]; origins=[]
    for scene in cfg['scenes']:
        marker=out/'sources/retest'/str(scene)/'capture.json'
        if not marker.exists():continue
        entry=load(marker)
        if not entry['available']:continue
        step=entry['step']
        file=out/'labels/retest'/str(scene)/f'{step:04d}'/'labels.json'
        if not file.exists():continue
        labels=load(file)
        with np.load(out/entry['path']/'candidates.npz') as d:
            p=d['i0_physical_scores'];w=d['i0_wm_prefix_reward'];beta=float(d['physical_beta'])
            pb=float(d['final_physical_score'][0]);wb=float(d['baseline_wm_prefix_reward'][0])
            actions=d['i0_applied_actions']
        branches={r['candidate']:r for r in labels['results']}
        y=[]
        for i in range(1,len(p)+1):
            b=branches[i]
            trace=read_steps(out/b['raw_path'])
            if not all(row['action_mapping_verified'] for row in trace):
                raise RuntimeError('Candidate action mapping mismatch')
            y.append(b['measured_windows'][0]['discounted_return'])
        physical=torch.tensor(np.r_[pb,p],dtype=torch.float64)
        reward=torch.tensor(np.r_[wb,w],dtype=torch.float64)
        mixed=relative_score(physical,reward,torch.zeros_like(reward),cfg['methods']['Hybrid']['joint_objective'])[0][1:].numpy()
        group=[]
        for i in range(len(p)):
            candidates.append(dict(scenario=scene,origin=step,candidate=i+1,physical_score=float(p[i]),
                wm_reward=float(w[i]),same_pool_joint_score=float(mixed[i]),actual_five_step_return=y[i]))
        for i,j in combinations(range(len(p)),2):
            # Exclude exact duplicate applied sequences from the information count.
            if np.array_equal(actions[i],actions[j]):continue
            dp=float(p[i]-p[j]);dw=float(w[i]-w[j]);dy=y[i]-y[j]
            if abs(beta*dp)>cfg['near_physical_logit_gap']:continue
            actual=np.sign(dy) if abs(dy)>cfg['actual_tie'] else 0
            def accuracy(gap):
                if not actual:return None
                return .5 if abs(gap)<=1e-6 else float(np.sign(gap)==actual)
            row=dict(scenario=scene,origin=step,i=i+1,j=j+1,physical_gap=dp,wm_gap=dw,actual_gap=dy,
                resolved=float(abs(dw)>=cfg['wm_reward_gap']),physical_correct=accuracy(dp),
                wm_correct=accuracy(dw),joint_correct=accuracy(mixed[i]-mixed[j]),
                wm_choice_gain=float((np.sign(dw)-np.sign(dp))*dy/2))
            group.append(row)
        rows.extend(group)
        if group:
            record=dict(scenario=scene,pairs=len(group),effective_pairs=sum(r['wm_correct'] is not None for r in group))
            for k in ('resolved','wm_choice_gain','physical_correct','wm_correct','joint_correct'):
                values=[r[k] for r in group if r[k] is not None]
                record[k]=float(np.mean(values)) if values else None
            record['accuracy_gain']=(record['wm_correct']-record['physical_correct']
                if record['wm_correct'] is not None else None)
            origins.append(record)
    atomic_csv(out/'candidate_sequences.csv',candidates)
    atomic_csv(out/'physical_near_pairs.csv',rows)
    atomic_csv(out/'near_pairs_by_map.csv',origins)
    summary=dict(origins_with_labels=len({r['scenario'] for r in candidates}),
        available_near_pairs=len(rows),effective_pairs=sum(r['wm_correct'] is not None for r in rows),
        **{k:interval(origins,k,cfg,reference=.5 if k.endswith('_correct') else 0.)
           for k in ('resolved','wm_choice_gain','physical_correct','wm_correct','joint_correct','accuracy_gain')})
    save_json(out/'layer1_statistics.json',summary)
    return summary


def performance(out,cfg):
    episodes=[];local=[];absolute=[]
    for scene in cfg['scenes']:
        for method in cfg['methods']:
            p=out/'closed'/method/str(scene)/'episode.json'
            if p.exists():
                row=load(p)
                if row['technical_cutoff']:raise RuntimeError('Technical cutoff in full result')
                trace=read_steps(p.with_name('steps.jsonl.gz'))
                if len(trace)!=row['length'] or not trace[-1]['done'] or not all(t['action_mapping_verified'] for t in trace):
                    raise RuntimeError('Complete episode verification failed')
                episodes.append(dict(method=method,**row))
    for marker in sorted((out/'paired').glob('*/*/results.json')):
        pair=load(marker);b={x['method']:x for x in pair['branches']}
        a,h=[read_steps(out/b[name]['raw_path']) for name in ('Physical','Hybrid')]
        if not pair['initial_state_reference_rng_verified'] or any(
            not row['action_mapping_verified'] or row['reference_trajectory']!=a[0]['reference_trajectory']
            for trace in (a,h) for row in trace):
            raise RuntimeError('Initial state/reference/action mapping mismatch')
        for n in cfg['local_windows']:
            if not all(any(m['window']==n for m in x['metrics']) for x in b.values()):continue
            window_a,window_h=a[:n],h[:n]
            common=min(len(window_a),len(window_h))
            ma,mh=measured(window_a[:common]),measured(window_h[:common])
            oa,oh=measured(window_a),measured(window_h)
            row=dict(scenario=pair['scenario'],step=pair['origin_step'],window=n,common_steps=common,
                     first_action_changed=a[0]['applied_action']!=h[0]['applied_action'])
            for k in LOCAL:
                u,v=(oa[k],oh[k]) if k in ('cost','crash','out_of_road','discounted_return') else (ma[k],mh[k])
                row[k]=v-u if u is not None and v is not None else None
                absolute.append(dict(scenario=row['scenario'],window=n,metric=k,physical=u,hybrid=v))
            local.append(row)
    atomic_csv(out/'episodes.csv',episodes)
    atomic_csv(out/'fixed_reference_pairs.csv',local)
    atomic_csv(out/'fixed_reference_absolute.csv',absolute)
    means={n:{k:float(np.mean([r[k] for r in episodes if r['method']==n]))
        for k in CLOSED} for n in cfg['methods']} if all(any(r['method']==n for r in episodes) for n in cfg['methods']) else {}
    by_window={str(n):{k:interval([r for r in local if r['window']==n],k,cfg)
                     for k in LOCAL} for n in cfg['local_windows']}
    result=dict(episodes=len(episodes),closed_means=means,
        closed_pairing=paired(episodes,baseline='Physical',samples=cfg['bootstrap_samples'],seed=cfg['bootstrap_seed']),
        fixed_reference=by_window)
    save_json(out/'layer2_statistics.json',result)
    return result


def fmt(value,scale=1):
    return 'NA' if value is None else f'{value*scale:.6g}'


def show_ci(item,scale=1):
    return f"{fmt(item['mean'],scale)} [{fmt(item['ci95_low'],scale)}, {fmt(item['ci95_high'],scale)}]"


def publish(out,cfg,info,stats):
    import csv
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def rows(name):
        f=out/name
        return list(csv.DictReader(f.open())) if f.exists() else []
    folder=out/'figures';folder.mkdir(exist_ok=True)
    figures=[]
    def save(fig,name):
        fig.tight_layout()
        for kind in ('png','pdf','svg'):
            path=folder/f'{name}.{kind}';fig.savefig(path,dpi=350,bbox_inches='tight');figures.append(str(path.relative_to(out)))
        plt.close(fig)
    cs=rows('candidate_sequences.csv');near=rows('physical_near_pairs.csv')
    if near:
        scene=int(near[0]['scenario']);group=[r for r in cs if int(r['scenario'])==scene]
        fig,axs=plt.subplots(1,2,figsize=(9,3.8))
        for ax,y,label in zip(axs,('wm_reward','actual_five_step_return'),('WM predicted 5-step reward','Actual 5-step return')):
            ax.scatter([float(r['physical_score']) for r in group],[float(r[y]) for r in group])
            for r in group:ax.annotate(r['candidate'],(float(r['physical_score']),float(r[y])),fontsize=8)
            ax.set(xlabel='Physical score',ylabel=label,title=f'Scene {scene}, same candidate pool')
        save(fig,'figure1_same_origin_candidate_scores')
        fig,axs=plt.subplots(1,2,figsize=(9,3.8))
        axs[0].scatter([abs(float(r['physical_gap'])) for r in near],[abs(float(r['wm_gap'])) for r in near],s=10,alpha=.45)
        axs[0].axhline(cfg['wm_reward_gap'],ls='--',color='.4')
        axs[0].set(xlabel='Physical score gap (near pairs)',ylabel='Absolute WM reward gap')
        keys=['physical_correct','wm_correct','joint_correct']
        for i,k in enumerate(keys):
            x=info[k]
            if x['mean'] is not None:
                y=x['mean'];axs[1].bar(i,100*y,yerr=[[100*max(y-x['ci95_low'],0)],[100*max(x['ci95_high']-y,0)]],capsize=4)
        axs[1].axhline(50,ls='--',color='.4')
        axs[1].set(xticks=range(3),xticklabels=['Physical','WM reward','Joint'],ylabel='5-step pair accuracy (%)')
        save(fig,'figure2_near_pairs_and_ranking')
    if any(v['discounted_return']['maps'] for v in stats['fixed_reference'].values()):
        fig,axs=plt.subplots(2,3,figsize=(11,6))
        for ax,k,title in zip(axs.flat,('lateral_error_rms','lateral_jerk_rms','body_clearance','mean_geometry_risk','discounted_return','planning_p95'),
             ('Lateral RMSE (m)','Lateral jerk RMS','Body clearance (m)','Geometry risk','Actual return','Planning P95 (ms)')):
            for i,n in enumerate(cfg['local_windows']):
                m=stats['fixed_reference'][str(n)][k]
                if m['mean'] is not None:
                    y=m['mean'];ax.errorbar(y,i,xerr=[[max(y-m['ci95_low'],0)],[max(m['ci95_high']-y,0)]],fmt='o')
            ax.axvline(0,ls='--',color='.4');ax.set(title=title,yticks=(0,1),yticklabels=('1 s','2 s'))
        fig.suptitle('Same frozen reference | Hybrid minus Physical | map-paired 95% CI')
        save(fig,'figure3_fixed_reference_effects')
        selected=next((m for s in cfg['scenes'] for m in sorted((out/'paired'/str(s)).glob('*/results.json'))),None)
        if selected:
            pair=load(selected);fig,axs=plt.subplots(2,2,figsize=(9,6))
            for br in pair['branches']:
                trace=read_steps(out/br['raw_path'])
                name=br['method'];t=[r['post_time'] for r in trace]
                axs[0,0].plot([r['ego_x'] for r in trace],[r['ego_y'] for r in trace],label=name)
                for ax,key in zip(axs.flat[1:],('actual_lateral_tracking_error','lateral_jerk','actual_min_body_clearance')):
                    ax.plot(t,[r[key] for r in trace],label=name)
            axs[0,0].axis('equal');axs[0,0].legend();axs[0,0].set_title('Actual XY (m)')
            for ax,label in zip(axs.flat[1:],('Lateral error (m)','Lateral jerk','Body clearance (m)')):
                ax.set(xlabel='Time (s)',title=label)
            fig.suptitle(f"Fixed SAC reference | {pair['scenario']}, step {pair['origin_step']}")
            save(fig,'figure4_fixed_reference_case')
    if stats['closed_means']:
        ep=rows('episodes.csv');fig,axs=plt.subplots(1,4,figsize=(12,3.6))
        for ax,k,title in zip(axs,('final_success','actual_discounted_return','lateral_jerk_rms','total_planning_p95_ms'),
                              ('Strict success (%)','Actual discounted return','Lateral jerk RMS','Planning P95 (ms)')):
            groups=[[float(x[k]) for x in ep if x['method']==name] for name in cfg['methods']]
            if k=='final_success':ax.bar(list(cfg['methods']),[np.mean(g)*100 for g in groups]);ax.set_ylim(0,105)
            else:ax.boxplot(groups,tick_labels=list(cfg['methods']))
            ax.set_title(title)
        save(fig,'figure5_full_episode_metrics')
    lines=['# Experiment 3：两种保留版 MPPI 的新场景配对复测','',
        f"注册 {len(cfg['scenes'])} 个新地图，执行种子 {cfg['seed']}。正式成功要求到达终点且全程无碰撞。",
        '规则组用降档的转向系数，混合组使用其原物理权重以及 1:0.25:0。',
        '因此闭环差异归属于两套保留控制器；同一候选池的评分分析单独检验 WM 识别信息。','',
        '## 第一层：物理近分候选','',
        f"物理 logit 差 ≤ {cfg['near_physical_logit_gap']}，排除执行序列完全相同的候选对。",
        f"有真实标签的地图数 {info['origins_with_labels']}；近分对 {info['available_near_pairs']}，真实回报有明确顺序的对 {info['effective_pairs']}。",
        f"WM 差值 ≥ {cfg['wm_reward_gap']} 的地图平均比例：{show_ci(info['resolved'],100)}%。",
        f"实际五步近分排序准确率（地图配对）：物理 {show_ci(info['physical_correct'],100)}%，WM {show_ci(info['wm_correct'],100)}%，共同池混合 {show_ci(info['joint_correct'],100)}%。",
        f"WM 相对物理的准确率差：{show_ci(info['accuracy_gain'],100)}pp；选择后的真实五步收益差：{show_ci(info['wm_choice_gain'])}。",
        '', '## 第二层：固定同一条 SAC 参考的实际执行','',
        '| 指标 | 1 秒差值 [95% CI] | 2 秒差值 [95% CI] |','|---|---:|---:|']
    for k in LOCAL:
        lines.append(f"| {k} | {show_ci(stats['fixed_reference']['10'][k])} | {show_ci(stats['fixed_reference']['20'][k])} |")
    lines.extend(['','以上差值均为 Hybrid − Physical。提前终止保留真实收益，几何和跟踪只比较共同有效步。','',
                  '## 完整闭环','','| 指标 | 纯物理 | 混合 |','|---|---:|---:|'])
    if stats['closed_means']:
        for k in CLOSED:
            lines.append(f"| {k} | {fmt(stats['closed_means']['Physical'][k])} | {fmt(stats['closed_means']['Hybrid'][k])} |")
    lines.extend(['','完整闭环配对区间见 layer2_statistics.json。正式运行使用多进程，时延为本机负载下实测。'])
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    save_json(out/'figure_manifest.json',dict(figures=figures,source='new captured candidate and real execution traces'))
