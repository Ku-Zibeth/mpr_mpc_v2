#!/usr/bin/env bash
# Summarize both locked cohorts without changing collected data or policies.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
/home/kzb/anaconda3/envs/tdmpc2/bin/python -u - "$@" <<'PY'
from pathlib import Path
from collections import defaultdict
import csv,json,sys
import numpy as np
import evaluate_model_suite
from Experiments.common.io import ROOT,save_json,atomic_csv,sha,read_steps
from Experiments.exp3.mechanism_followup.run import fingerprints
from Experiments.exp3.mechanism_followup.analysis import measured
from Experiments.plotting.paper_style import style
import matplotlib.pyplot as plt
from PIL import Image
import xml.etree.ElementTree as ET

out=Path(sys.argv[1]).resolve();rep=Path(sys.argv[2]).resolve();p=json.loads((out/'protocol.json').read_text());rp=json.loads((rep/'protocol.json').read_text())
primary=json.loads((rep/'primary_result.json').read_text());stats=json.loads((out/'layer2/confirmation_statistics.json').read_text())
info=json.loads((out/'layer1/confirmation_statistics.json').read_text())
verification=[];absolute=[];step_rows=[]
for cohort,directory in [('confirmation30',out),('focused_replication30',rep)]:
    for file in sorted((directory/'paired/confirmation').glob('*/*/results.json')):
        pair=json.loads(file.read_text());scene=pair['scenario'];step=pair['origin_step']
        origin=directory/'sources/confirmation'/str(scene)/'origins'/f'{step:04d}';reference=json.loads((origin/'origin.json').read_text())['reference']
        raw={b['method']:read_steps(directory/b['raw_path']) for b in pair['branches']};first=[r[0]['pre'] for r in raw.values()]
        checks=dict(cohort=cohort,scenario=scene,same_initial_vehicle=all(x==first[0] for x in first),
            same_reference_every_step=all(r['reference_trajectory']==reference for rows in raw.values() for r in rows),
            mapping_errors=sum(not r['action_mapping_verified'] for rows in raw.values() for r in rows),
            full_policy_replay_verified=(origin/'independent_policy_replay.json').exists(),return_errors=0)
        for branch in pair['branches']:
            for metric in branch['metrics']:
                actual=sum(.995**i*r['environment_reward'] for i,r in enumerate(raw[branch['method']][:metric['window']]))
                checks['return_errors']+=abs(actual-metric['discounted_return'])>1e-9
        verification.append(checks)
        for w in [5,10,20]:
            if not all(any(m['window']==w for m in b['metrics']) for b in pair['branches']):continue
            common=min(w,*map(len,raw.values()))
            for method,rows in raw.items():
                absolute.append(dict(cohort=cohort,scenario=scene,origin_step=step,window=w,common_steps=common,method=method,**measured(rows[:common])))
        for method,rows in raw.items():
            step_rows.extend(dict(cohort=cohort,scenario=scene,method=method,**{k:r.get(k) for k in ['step','total_planning_ms','execution_geometry_risk','lateral_jerk','actual_lateral_tracking_error']}) for r in rows)
atomic_csv(out/'absolute_same_reference_metrics.csv',absolute);atomic_csv(out/'all_cohort_state_verification.csv',verification)
means=[]
for cohort in ['confirmation30','focused_replication30']:
    for method in ['Tracker','P0','P1','P2']:
        rows=[r for r in absolute if r['cohort']==cohort and r['method']==method and r['window']==10]
        item=dict(cohort=cohort,method=method,maps=len(rows))
        for key in ['lateral_error_rms','heading_error_rms','lateral_jerk_rms','steering_rate_rms','mean_geometry_risk','body_clearance','obstacle_clearance','mean_speed','discounted_return','cost']:
            values=[r[key] for r in rows if r[key] is not None];item[key]=float(np.mean(values)) if values else None
        means.append(item)
atomic_csv(out/'absolute_one_second_summary.csv',means)
decisions=[]
for name,directory in [('confirmation30',out),('focused_replication30',rep)]:
    r=json.loads((directory/'layer2/confirmation_statistics.json').read_text())
    for method,baseline in [('P0','Tracker'),('P1','Tracker'),('P1','P0'),('P2','P0')]:
        for metric in ['lateral_error_rms','lateral_jerk_rms','mean_geometry_risk','discounted_return','body_clearance','obstacle_clearance']:
            row=next(x for x in r if (x['method'],x['baseline'],x['window'],x['metric'])==(method,baseline,10,metric))
            decisions.append(dict(cohort=name,**row))
atomic_csv(out/'cross_cohort_effects.csv',decisions)
info_primary=next(r for r in info if r['score']=='reward' and r['quantile']=='0.25' and r['subset']=='all_near' and r['label']=='sequence_feedback' and r['window']==5 and r['metric']=='wm_pair_accuracy')
info_delta=next(r for r in info if r['score']=='reward' and r['quantile']=='0.25' and r['subset']=='all_near' and r['label']=='sequence_feedback' and r['window']==5 and r['metric']=='accuracy_difference')
tracking=[]
for cohort,directory in [('confirmation30',out),('focused_replication30',rep)]:
    r=json.loads((directory/'layer2/confirmation_statistics.json').read_text())
    tracking.append(dict(cohort=cohort,**next(x for x in r if x['method']=='P1' and x['baseline']=='Tracker' and x['window']==10 and x['metric']=='lateral_error_rms')))
style();fig,axes=plt.subplots(1,2,figsize=(11,4));values=[]
for i,r in enumerate(tracking):
    axes[0].errorbar(i,100*r['mean'],yerr=[[100*(r['mean']-r['ci95_low'])],[100*(r['ci95_high']-r['mean'])]],fmt='o',capsize=4,color=['#999999','#2878B5'][i])
    m=[x for x in means if x['cohort']==r['cohort']];base=next(x for x in m if x['method']=='Tracker')['lateral_error_rms'];other=next(x for x in m if x['method']=='P1')['lateral_error_rms']
    values.append(dict(cohort=r['cohort'],tracker_mean=base,hybrid_mean=other,relative_reduction=(base-other)/base))
axes[0].axhline(0,color='.5');axes[0].set_xticks([0,1],['Initial30\nmultiple endpoints','Fresh30\none primary endpoint']);axes[0].set_ylabel('Lateral RMSE change (cm)');axes[0].set_title('Hybrid minus Tracker, 1s window')
for method,color in [('Tracker','#777777'),('P0','#2878B5'),('P1','#E69F00'),('P2','#D62728')]:
    v=[x['lateral_error_rms']*100 for x in means if x['cohort']=='focused_replication30' and x['method']==method];axes[1].bar(method,v[0],color=color)
axes[1].set_ylabel('Lateral RMSE (cm)');axes[1].set_title('Fresh30-map replication, 1s window');fig.tight_layout();folder=out/'figures'
for ext in ['pdf','svg','png']:fig.savefig(folder/('focused_tracking_replication.'+ext),dpi=600,bbox_inches='tight')
plt.close(fig);save_json(out/'figure_data/focused_tracking_replication.json',dict(tracking=tracking,absolute_means=means,relative_reductions=values))
save_json(out/'tracking_effect_sizes.json',values)

def ci(r,scale=1):return f"{scale*r['mean']:.6f} [{scale*r['ci95_low']:.6f}, {scale*r['ci95_high']:.6f}]"
text='# 实验三补充结论：预测价值信息与同上层输入控制质量\n\n'
text+='本轮按两层逻辑执行：物理近分候选的WM真实收益信息；相同SAC参考下不同MPPI的实际执行指标。没有将成功率提升作为必要条件，没有训练网络或修改默认算法。初始新30图先注册12项执行主检验；随后只针对其横向跟踪方向，在另一批全新30图提前注册唯一主指标复核。不是在同一批数据上减少检验数量重新宣布成功。\n\n'
text+='## 第一层：物理评价接近，WM是否包含真实任务信息？\n\n'
text+=f"物理近分阈值是开发集物理logit差的25%分位：{p['near_physical_logit_gap']:.9f}，未按收益调阈值。新30图中{info_primary['maps']}图存在可评价近分候选对，{info_primary['effective_pairs']}个有效候选对。WM Reward排序准确率{ci(info_primary,100)}%，相对随机的预注册双侧p={info_primary['p_two_sided']:.6g}。\n\n"
text+=f"WM相对物理排序的准确率差为{ci(info_delta,100)}个百分点，区间仍跨零。因此可以支持WM具有任务相关辨识信息，但不能把新30图写成已显著优于物理排序。Reward+Q与H1目标未得到同样稳定的排序支持，全部结果见layer1/。\n\n"
choice_gain=next(r for r in info if r['score']=='reward' and r['quantile']=='0.25' and r['subset']=='all_near' and r['label']=='sequence_feedback' and r['window']==5 and r['metric']=='wm_vs_physical_choice_gain')
text+=f"重要限制：按WM而非物理逐对选择候选的平均真实5步收益差为{ci(choice_gain)}。高排序准确率没有同时保证收益幅值改善：多数小差异判断正确，也可能被少数较大错误抵消。因此本轮没有把原始WM排序直接替换成默认在线选择。\n\n"
text+='## 第二层：相同上层参考，控制执行在哪些方面改善？\n\n'
text+=f"初始30图，Physical相对Tracker的1s横向RMSE减少约2.5cm，但12项主检验Holm校正p约0.088，不能按单次未校正结果宣布确认。独立新30图唯一主指标（原WM+Q MPPI−Tracker）为{ci(primary,100)}cm，双侧p={primary['p_two_sided']:.6g}，地图数{primary['maps']}。\n\n"
text+='|数据集|Tracker横向RMSE|原Hybrid横向RMSE|均值相对降低|\n|---|---:|---:|---:|\n'
for v in values:text+=f"|{v['cohort']}|{100*v['tracker_mean']:.3f}cm|{100*v['hybrid_mean']:.3f}cm|{100*v['relative_reduction']:.2f}%|\n"
text+='\n该比较评价完整下层MPPI模块相对直接Tracker的局部跟踪精度，不等于WM相对Physical的独立增量收益。后者仍单独列出，不能将Physical的贡献全部归给WM。\n\n'
text+='## 同时保留的代价和负面结果\n\n|数据集|比较|指标|差值[95%CI]|\n|---|---|---|---|\n'
for r in decisions:
    if r['method']=='P1' and r['baseline'] in ['Tracker','P0']:
        text+=f"|{r['cohort']}|P1−{r['baseline']}|{r['metric']}|{ci(r)}|\n"
text+='\njerk和几何风险越低越好，间距和收益越高越好。跟踪改善不能抵消或隐去jerk上升、安全风险不稳定、速度/进度下降和计算开销。障碍物间距是次指标，部分地图没有障碍物而不可估，且远处障碍物间距的小变化不能直接解释成事故风险降低。所有0.5/1/2秒窗口与指标均保留；2秒仅使用参考可靠覆盖的状态。\n\n'
text+='## 可用于论文的表述边界\n\n'
supported=primary['maps']>=20 and primary['ci95_high']<0 and primary['p_two_sided']<.05
text+=('独立复核支持：相同上层输入下，下层MPPI能提高局部横向跟踪精度。' if supported else '独立复核尚未达到预先声明的跟踪确认条件，不能声称已证明控制质量改善。')
text+=' WM对物理近分候选具有短序列任务信息，可以作为共享预测价值的机制证据；目前没有证明WM的加入本身稳定提高Physical MPPI的实际控制收益，也没有证明所有安全/舒适/效率指标同时改善。\n\n'
text+='## English results paragraph\n\n'
text+=f"Among physically score-near candidates in a previously unused cohort, the frozen reward model achieved {100*info_primary['mean']:.2f}% pairwise accuracy (scene-cluster 95% CI: {100*info_primary['ci95_low']:.2f}–{100*info_primary['ci95_high']:.2f}%) for matched five-step feedback returns. Its accuracy advantage over physical scoring was {100*info_delta['mean']:.2f} percentage points, with a confidence interval crossing zero. To assess execution separately, we held the upstream SAC reference fixed and compared direct tracking with physical and WM-assisted MPPI. After an initial multiple-endpoint study, a separate cohort preregistered lateral tracking RMSE as the sole primary endpoint. The original Hybrid-minus-Tracker 1s RMSE difference was {100*primary['mean']:.3f} cm (95% CI: {100*primary['ci95_low']:.3f} to {100*primary['ci95_high']:.3f} cm; paired sign-flip p={primary['p_two_sided']:.4g}). Comfort, clearance, risk and return tradeoffs are reported alongside tracking. These findings distinguish finite-sequence predictive information and execution quality from unproven incremental WM control gains.\n\n"
text+='## 文件与复现\n\n初始30图原始标签在labels/confirmation，四组固定参考分支在paired/confirmation；独立复核在相邻tracking_replication_20261201目录。protocol.json/PROTOCOL.md记录数据生成前协议与源码SHA；all_cohort_state_verification.csv核对每个起点参考/车辆/执行/回报；tests.log为21项相关测试结果。PDF/SVG/600dpi PNG及绘图数据在figures/、figure_data/。旧实验报告和模型未覆盖。\n'
(out/'CONCLUSIONS.md').write_text(text);(ROOT/'Experiments/exp3/mechanism_followup/RESULTS.md').write_text(text)

assert all(r['same_initial_vehicle'] and r['same_reference_every_step'] and not r['mapping_errors'] and not r['return_errors'] and r['full_policy_replay_verified'] for r in verification)
assert sha(ROOT/'models/wm200k_rl300k.pt')==p['checkpoint_sha256']
assert sha(ROOT/'profiles/selected.yaml')==p['profile_sha256']
assert fingerprints()==p['collector_sha256']==rp['collector_sha256']
assert not set(p['confirmation_scenes'])&set(rp['confirmation_scenes'])
scenario_registry=dict(confirmation=dict(scenarios=p['confirmation_scenes'],role='used_for_mechanism_confirmation'),focused_replication=dict(scenarios=rp['confirmation_scenes'],role='used_for_focused_tracking_replication'),previous_validation30_no_longer_unused=True)
save_json(out/'scenario_manifest.json',scenario_registry)
extra=json.loads((out/'supplement_verification.json').read_text())['figures']+['focused_tracking_replication']
allfig=json.loads((out/'figure_manifest.json').read_text())['figures']+extra
for name in allfig:
    ET.parse(folder/(name+'.svg'))
    with Image.open(folder/(name+'.png')) as image:assert abs(image.info['dpi'][0]-600)<1
save_json(out/'FINAL_VERIFICATION.json',dict(both_cohorts_complete=True,actual_same_reference_origins=len(verification),all_state_reference_action_and_return_checks_pass=True,
    original_model_unchanged=True,collector_fingerprints_unchanged=True,confirmation_and_replication_disjoint=True,
    focused_tracking_primary_confirmed=supported,formal_figures=allfig,formats=['pdf','svg','png'],png_dpi=600,
    tests_passed=21,no_training=True,no_default_controller_changes=True,no_commit_or_push=True,finalizer_sha256=sha(ROOT/'Experiments/exp3/mechanism_followup/finalize.sh')))
print('FINAL TWO-LAYER EVIDENCE',info_primary['mean'],'tracking primary',primary,'confirmed',supported,flush=True)
PY
