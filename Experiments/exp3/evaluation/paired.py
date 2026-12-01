import json,time
import numpy as np
import torch
from Experiments.common.io import save_json,path_record,clean,state
from Experiments.common.telemetry import Recorder
from Experiments.exp3.evaluation.engine import save_rows,window_metrics
from Experiments.exp3.scoring.local_mppi import CoordinatedMPPI,clone_for


def first_actions(runner,origin,methods):
    p=runner.agent.planner;inputs=runner.mp.last_inputs;actions={};metadata={}
    for name,options in methods.items():
        shadow=clone_for(p,options)
        shadow.generator.set_state(origin['generator'])
        result=shadow.plan(inputs['z_t'],inputs['baseline'],eval_mode=True,tracking_evaluator=p.tracking_evaluator,tracking_context=inputs['tracking_context'])
        if not torch.equal(shadow.generator.get_state(),origin['post_generator']):raise RuntimeError('Planner did not use the common original sampling budget')
        actions[name]=result.action.detach().cpu().numpy().copy()
        metadata[name]=dict(options=options,metrics=result.metrics)
    return actions,metadata


def paired_origin(runner,directory,output,protocol,methods,mode):
    marker=output/'results.json'
    if marker.exists():return
    output.mkdir(parents=True,exist_ok=True)
    origin=torch.load(directory/'origin_state.pt',map_location='cpu',weights_only=False)
    obs,source=runner.restore(origin);actions,details=first_actions(runner,origin,methods)
    save_json(output/'road.json',runner.geometry.export());branches=[];aliases={}
    for name,options in methods.items():
        key=actions[name].tobytes() if mode=='h1' else json.dumps(options,sort_keys=True)
        if key in aliases:
            branches.append(dict(aliases[key],method=name,reused_from_method=aliases[key]['method']));continue
        obs,source=runner.restore(origin);runner.recorder=Recorder();rows=[];p=runner.agent.planner
        fixed=origin['reference_object'];local=None
        if mode=='fixed':
            local=clone_for(p,options)
            local.generator.set_state(origin['generator'])
        length=20 if mode=='h1' or fixed.horizon>=2.5 else 10
        for step in range(1,length+1):
            started=time.perf_counter()
            if mode=='h1':
                command=actions[name].copy() if step==1 else runner.act(obs)[0]
                obs,row,done=runner.step_row(obs,command,step=step,planning_ms=1000*(time.perf_counter()-started),tag=name)
            else:
                vehicle=runner.env.unwrapped_metadrive.agent;pre=state(vehicle)
                nominal=np.asarray(p.structured.controller._track_path(vehicle,fixed)[0],np.float32)
                baseline=p.action_adapter.path_to_actions(fixed,vehicle,required_steps=p.horizon+1,control_dt=.1,device=p.device)
                baseline[0]=torch.as_tensor(nominal,device=p.device)
                width,wheelbase,steering=p._vehicle_geometry(vehicle)
                safety=p.safety.context(p.structured.planner,vehicle,width=width,wheelbase=wheelbase,max_steering=steering)
                ctx=p.tracking_evaluator.context(vehicle,fixed,safety,.02,p.structured.controller)
                result=local.plan(p.evaluator.encode(obs),baseline,eval_mode=True,tracking_evaluator=p.tracking_evaluator,tracking_context=ctx)
                command=result.action.detach().cpu().numpy();latency=1000*(time.perf_counter()-started)
                obs,reward,done,info=runner.env.step(command)
                row=runner.recorder.row(runner.env,pre,None,command,command,info,reward,done,runner.geometry,
                    scene=origin['scene'],method='B_mpr_mpc_lambda0p5_q',step=step,
                    perturbation=dict(kind='nominal',severity=0.,nominal_action=nominal.tolist()),planning_ms=latency,
                    reference=origin['reference'],fixed=True,selected_sequence=clean(result.selected_sequence),
                    predicted_xy=clean(result.selected_consequence['positions']),metrics={'mppi/'+k:v for k,v in result.metrics.items()})
            row.update(method=name,origin_step=origin['step'],experiment='B1_first_action' if mode=='h1' else 'B2_fixed_reference',
                frozen_reference=mode=='fixed',future_controls='common frozen Physical policy' if mode=='h1' else 'method-specific receding optimization of SAME frozen reference')
            rows.append(row)
            if done:break
        raw=output/f'{name}.jsonl.gz';save_rows(raw,rows)
        metrics=window_metrics(rows,windows=(5,10,20) if length==20 else (5,10),gamma=runner.gamma)
        item=dict(method=name,scenario=origin['scene'],origin_step=origin['step'],first_action=actions[name].tolist(),
            raw_path=str(raw.relative_to(runner.out)),metrics=metrics,reused_from_method=None,initial_state_verified=True)
        branches.append(item);aliases[key]=item
    # Common valid windows are measured from the REAL prefixes, not padded.
    from Experiments.common.io import read_steps
    for window in [5,10,20]:
        available=[b for b in branches if any(m['window']==window for m in b['metrics'])]
        if len(available)!=len(methods):continue
        common=min(next(m['valid_steps'] for m in b['metrics'] if m['window']==window) for b in available)
        for b in available:
            rows=read_steps(runner.out/b['raw_path'])[:common]
            metric=next(m for m in b['metrics'] if m['window']==window)
            metric.update(common_valid_steps=common,common_discounted_return=sum(runner.gamma**i*r['environment_reward'] for i,r in enumerate(rows)),
                common_cost=sum(r['safety_cost'] for r in rows))
    save_json(marker,dict(scenario=origin['scene'],origin_step=origin['step'],mode=mode,
        methods=details,branches=branches,initial_state_reference_rng_verified=True))
    print('PAIRED REAL',mode,origin['scene'],origin['step'],flush=True)
