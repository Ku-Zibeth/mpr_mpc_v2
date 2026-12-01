import csv,itertools,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from Experiments.common.io import ROOT,save_json,sha,read_steps
from Experiments.plotting.paper_style import style
from Experiments.plotting.road_renderer import road,actor_patch,inset
from Experiments.exp3.diagnosis.analyze import datasets,original_hybrid

COLORS={'P0':'#2878B5','P1':'#E69F00','Selected':'#D62728'}
LABELS={'P0':'Physical MPPI','P1':'Original Hybrid','Selected':'Selected Hybrid / Physical if rejected'}


def plot_all(out,manifest):
    style();figures=[]
    def save(fig,name,data):
        path=out/'figures'/name;path.parent.mkdir(parents=True,exist_ok=True)
        for ext in ['pdf','svg','png']:fig.savefig(path.with_suffix('.'+ext),dpi=600,bbox_inches='tight')
        plt.close(fig);save_json(out/'figure_data'/f'{name}.json',data);figures.append(name)
    split='test' if any((out/'labels/test').glob('*/*/labels.json')) else 'development'
    groups=list(datasets(out,split));phase=out/('test_ranking' if split=='test' else 'phase1_diagnosis')
    lock=out/'phase2_selection/selected_hybrid.json';chosen=json.loads(lock.read_text())['options'] if lock.exists() else None
    def chosen_score(data):
        p=data['i0_physical_scores']
        if not chosen or chosen.get('id','P0')=='P0':return p,data['i0_wm_scores']
        import torch
        from Experiments.exp3.scoring.fusion import calibrated_weights
        v=data['i0_wm_prefix_reward']+chosen['kappa']*(data['i0_wm_discounted_terminal_q']-chosen.get('eta',0)*data['i0_wm_q_std']*data['i0_wm_terminal_discount'])
        w,_=calibrated_weights(torch.tensor(p,dtype=torch.float32),torch.tensor(v,dtype=torch.float32),torch.tensor(data['i0_physical_weights'],dtype=torch.float32),beta=float(data.get('physical_beta',.5)),options=chosen)
        return np.log(np.maximum(w.numpy(),1e-30)),v
    ranking_file=phase/'ranking_statistics.json';summaries=json.loads(ranking_file.read_text()) if ranking_file.exists() else []
    selected=groups[:min(6,len(groups))] # fixed first origins, never sorted by improvement
    for labels,data,origin in selected:
        lookup={r['candidate']:next((m for m in r['measured_windows'] if m['window']==20),None) for r in labels['results'] if r['label']=='first_action_common_physical'}
        actual=np.array([lookup[i]['discounted_return'] for i in range(1,9)]);p=data['i0_physical_scores'];wm=data['i0_wm_scores']
        hybrid=original_hybrid(p,wm,float(data.get('physical_beta',.5)))
        selected_score,selected_value=chosen_score(data)
        colors=plt.get_cmap('tab10')(np.arange(8));fig,axes=plt.subplots(1,3,figsize=(14,4))
        road(axes[0],json.loads((origin/'road.json').read_text()))
        points=data['i0_physical_states'][:,:,:2]
        for i,xy in enumerate(points):axes[0].plot(xy[:,0],xy[:,1],color=colors[i],label=f'C{i+1}')
        ref=np.array(json.loads((origin/'origin.json').read_text())['reference']['xy']);axes[0].plot(ref[:,0],ref[:,1],'--',color='.5',label='SAC reference')
        center=points[0,0];axes[0].set_xlim(center[0]-5,center[0]+15);axes[0].set_ylim(center[1]-8,center[1]+8);axes[0].legend(fontsize=5,ncol=3)
        axes[0].set_title('Physical predictions, not real trajectories')
        axes[1].scatter(p,wm,c=colors)
        for i in range(8):axes[1].annotate(f'C{i+1}',(p[i],wm[i]),fontsize=7)
        for name,values,marker in [('Physical best',p,'o'),('WM best',wm,'D'),('Hybrid best',hybrid,'v'),('Actual best',actual,'*')]:
            i=int(np.argmax(values));axes[1].scatter(p[i],wm[i],marker=marker,s=110,facecolors='none',edgecolors=colors[i],label=name)
        axes[1].scatter(data['final_physical_score'][0],data['baseline_wm_scores'][0],marker='s',color='black',label='SAC baseline')
        axes[1].legend(fontsize=5)
        axes[1].set_xlabel('Physical score');axes[1].set_ylabel('Predicted Reward + Q')
        for name,score,color in [('Physical',p,COLORS['P0']),('WM',wm,'.5'),('Original Hybrid',hybrid,COLORS['P1']),('Selected',selected_score,COLORS['Selected']),('Actual 2s',actual,'black')]:
            rank=np.argsort(np.argsort(-score,kind='stable'),kind='stable')+1;axes[2].plot(np.arange(1,9),rank,'o-',color=color,label=name)
        axes[2].set_xlabel('Candidate ID');axes[2].set_ylabel('Within-origin rank (1=best)');axes[2].invert_yaxis();axes[2].legend(fontsize=6)
        fig.suptitle(f'{split}: scene {labels["scene"]}, step {labels["step"]}; first physical Top8')
        fig.tight_layout();save(fig,f'3A1_{labels["scene"]}_{labels["step"]}',dict(physical=p,wm=wm,actual_H1_return20=actual,hybrid=hybrid,physical_predictions=points))
    rows=[]
    csvpath=phase/'ranking_diagnostics.csv'
    if csvpath.exists():
        for r in csv.DictReader(csvpath.open()):
            if r['label']=='first_action_common_physical' and r['window']=='20' and r['subset']=='all':rows.append(r)
    methods=['physical','reward_q','original_hybrid','selected_hybrid']
    if rows:
        fig,ax=plt.subplots(figsize=(8,4));arrays=[]
        for method in methods:arrays.append([float(r['spearman']) for r in rows if r['score']==method and r.get('spearman')])
        from scipy.stats import spearmanr
        physical_wm=[float(spearmanr(d['i0_physical_scores'],d['i0_wm_scores']).statistic) for _,d,_ in groups if np.ptp(d['i0_physical_scores'])>0 and np.ptp(d['i0_wm_scores'])>0]
        arrays=[physical_wm]+arrays
        ax.boxplot([a or [np.nan] for a in arrays],tick_labels=['Physical–WM']+methods);ax.set_ylabel('Within-state Spearman (remaining columns vs actual2s)');fig.tight_layout()
        save(fig,'3A2_ranking_correlation',dict(methods=methods,spearman=arrays,unit='origins, dependent within scenes'))
    summary=[r for r in summaries if r['label']=='first_action_common_physical' and r['window']==20 and r['subset']=='all' and r['score'] in methods]
    if summary:
        fig,axes=plt.subplots(1,4,figsize=(14,4))
        for ax,key in zip(axes,['pair_accuracy','top1_accuracy','top1_regret','safe_pair_accuracy']):
            for i,r in enumerate(summary):
                actual_key=key
                if key=='safe_pair_accuracy':
                    r=next((s for s in summaries if s['score']==r['score'] and s['label']=='first_action_common_physical' and s['window']==20 and s['subset']=='native_no_event'),{})
                    actual_key='pair_accuracy'
                if r.get(actual_key) is None:continue
                mean=r[actual_key];lo=r[actual_key+'_ci95_low'];hi=r[actual_key+'_ci95_high']
                ax.bar(i,mean,color=['#2878B5','#999999','#E69F00','#D62728'][i%4]);ax.errorbar(i,mean,yerr=[[max(mean-lo,0)],[max(hi-mean,0)]],fmt='none',color='black',capsize=3)
            ax.set_xticks(range(len(summary)),[r['score'].replace('_','\n') for r in summary],fontsize=7);ax.set_ylabel(key.replace('_',' '))
        fig.tight_layout();save(fig,'3A3_ranking_accuracy',summary)
    if groups:
        gaps=[]
        for labels,data,origin in groups:
            lookup={r['candidate']:next(m for m in r['measured_windows'] if m['window']==20) for r in labels['results'] if r['label']=='first_action_common_physical'}
            for i,j in itertools.combinations(range(8),2):gaps.append([data['i0_physical_scores'][i]-data['i0_physical_scores'][j],data['i0_wm_scores'][i]-data['i0_wm_scores'][j],lookup[i+1]['discounted_return']-lookup[j+1]['discounted_return']])
        g=np.array(gaps);fig,ax=plt.subplots(figsize=(7,5));sc=ax.scatter(g[:,0],g[:,1],c=g[:,2],cmap='coolwarm',s=12,alpha=.5)
        ax.axhline(0,color='.5',lw=.5);ax.axvline(0,color='.5',lw=.5);ax.set_xlabel('Within-origin physical score difference');ax.set_ylabel('Within-origin WM value difference');fig.colorbar(sc,label='Actual H1+Physical 2s return difference')
        fig.tight_layout();save(fig,'3A4_value_complementarity',dict(pairs=g,dependence='Candidate pairs are not independent scene samples'))
        labels,data,origin=groups[0];pw=data['i0_physical_weights'];logits=original_hybrid(data['i0_physical_scores'],data['i0_wm_scores'],float(data.get('physical_beta',.5)));hw=np.exp(logits-logits.max());hw/=hw.sum()
        fig,axes=plt.subplots(1,2,figsize=(10,4));x=np.arange(8)
        s,_=chosen_score(data);sw=np.exp(s-s.max());sw/=sw.sum()
        if not chosen or chosen.get('id','P0')=='P0':sw=pw
        axes[0].bar(x-.22,pw,width=.22,label='Physical',color=COLORS['P0']);axes[0].bar(x,hw,width=.22,label='Original Hybrid',color=COLORS['P1']);axes[0].bar(x+.22,sw,width=.22,label='Selected',color=COLORS['Selected']);axes[0].set_xlabel('Same first-iteration physical elite ID');axes[0].set_ylabel('Elite weight');axes[0].legend()
        delta=np.linalg.norm(data['original_final_mean']-data['final_mean']);action_delta=np.linalg.norm(data['original_hybrid_selected_action']-data['physical_selected_action'])
        axes[1].bar([0,1],[delta,action_delta],color=COLORS['P1']);axes[1].set_xticks([0,1],['Final mean L2 change','Actual first-action L2 change']);fig.tight_layout()
        save(fig,'3A5_search_distribution',dict(physical_weights=pw,original_hybrid_weights=hw,mean_delta=delta,first_action_delta=action_delta))
    stats=out/'exp3b_realized_value/paired_value_statistics.json';local=json.loads(stats.read_text()) if stats.exists() else []
    if local:
        fig,ax=plt.subplots(figsize=(7,4))
        for method in ['P1','Selected']:
            r=sorted([r for r in local if r['kind']=='h1' and r['method']==method and r['population']=='all_states'],key=lambda r:r['window'])
            if not r:continue
            t=[r['window']*.1 for r in r];ax.plot(t,[x['return_gain'] for x in r],'o-',color=COLORS[method],label=LABELS[method]);ax.fill_between(t,[x['return_gain_ci95_low'] for x in r],[x['return_gain_ci95_high'] for x in r],color=COLORS[method],alpha=.15)
        ax.set_xlabel('Realized continuation time (s)');ax.set_ylabel('Actual discounted return gain vs Physical');ax.legend();fig.tight_layout();save(fig,'3B1_realized_value',local)
        rows=list(csv.DictReader((out/'exp3b_realized_value/paired_value_results.csv').open()));rows=[r for r in rows if r['kind']=='h1' and r['window']=='20' and r['method']!='P0']
        fig,ax=plt.subplots(figsize=(7,5))
        for method in ['P1','Selected']:
            r=[r for r in rows if r['method']==method];ax.scatter([float(x['cost_gain']) for x in r],[float(x['return_gain']) for x in r],color=COLORS[method],label=LABELS[method],alpha=.6)
        ax.axhline(0,color='.5');ax.axvline(0,color='.5');ax.set_xlabel('Actual safety-cost change (negative=better)');ax.set_ylabel('Actual 2s return gain');ax.legend();fig.tight_layout();save(fig,'3B2_quality_value_tradeoff',rows)
    all_pairs=sorted((out/'exp3b_realized_value/h1').glob('*/*/results.json'));paired_paths=[]
    # First case in each PREDEFINED effect category, never best positive gain.
    categories={}
    for p in all_pairs:
        o=json.loads(p.read_text());base=next(b for b in o['branches'] if b['method']=='P0');other=next(b for b in o['branches'] if b['method']=='P1')
        a=next(m for m in base['metrics'] if m['window']==20)['discounted_return'];b=next(m for m in other['metrics'] if m['window']==20)['discounted_return']
        category='positive' if b-a>1e-4 else 'negative' if b-a< -1e-4 else 'near_tie'
        categories.setdefault(category,p)
    paired_paths=(list(categories.values())+[p for p in all_pairs if p not in categories.values()])[:6]
    for file in paired_paths:
        item=json.loads(file.read_text());fig,ax=plt.subplots(figsize=(8,5));geo=json.loads((file.parent/'road.json').read_text());road(ax,geo);traces=[]
        initial=out/'sources/test'/str(item['scenario'])/'origins'/f"{item['origin_step']:04d}"/'origin.json'
        if initial.exists():
            origin=json.loads(initial.read_text());ref=np.asarray(origin['reference']['xy']);ax.plot(ref[:,0],ref[:,1],'--',color='.5',label='Initial SAC reference (later replanned)')
            for actor in origin.get('initial_actors',[]):actor_patch(ax,actor,alpha=.25)
        for b in item['branches']:
            rows=read_steps(out/b['raw_path']);points=np.array([[rows[0]['pre']['x'],rows[0]['pre']['y']]]+[[r['ego_x'],r['ego_y']] for r in rows]);method=b['method']
            ax.plot(points[:,0],points[:,1],color=COLORS[method],label=LABELS[method]);traces.append((points,COLORS[method],LABELS[method]))
            for index in [0,4,9,19]:
                if index<len(rows):actor_patch(ax,rows[index]['post']|dict(shape='obb'),color=COLORS[method],alpha=.15)
        center=traces[0][0][0];inset(ax,geo,traces,center,[.62,.55,.34,.35]);ax.set_xlim(center[0]-12,center[0]+35);ax.set_ylim(center[1]-15,center[1]+20);ax.legend(fontsize=7);fig.tight_layout();save(fig,f'3B3_{item["scenario"]}_{item["origin_step"]}',item)
    path=out/'exp3b_realized_value/summary.csv';summary=list(csv.DictReader(path.open())) if path.exists() else []
    test=[r for r in summary if r['split']=='test']
    if test:
        fig,axes=plt.subplots(2,3,figsize=(11,7))
        for ax,key in zip(axes.flat,['final_success','episode_crash','episode_out_of_road','final_route_completion','return','sum_cost']):
            for i,r in enumerate(test):ax.bar(i,float(r[key]),color=COLORS.get(r['method'],'.5'))
            ax.set_xticks(range(len(test)),[r['method'] for r in test]);ax.set_ylabel(key.replace('_',' '))
        fig.tight_layout();save(fig,'3B4_closed_loop_performance',test)
        fig,ax=plt.subplots(figsize=(7,4))
        for r in test:
            x=float(r['total_planning_p95_ms']);y=100*float(r['final_success']);ax.scatter(x,y,color=COLORS.get(r['method'],'.5'));ax.annotate(r['method'],(x,y))
        ax.axvline(100,color='.5',ls='--');ax.set_xlabel('Episode-mean full planning P95 (ms; resource sharing recorded)');ax.set_ylabel('Collision-free success (%)');fig.tight_layout();save(fig,'3B5_performance_computation',test)
    save_json(out/'figure_manifest.json',dict(figures=figures,formats=['pdf','svg','png'],png_dpi=600,actual_data_only=True,
        source_cohort=split,incomplete_families_not_fabricated=True,plotting_code_sha256=sha(ROOT/'Experiments/exp3/plotting/figures.py')))
