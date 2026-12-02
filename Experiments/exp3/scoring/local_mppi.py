"""Opt-in fusion; inherited Gaussian/AR(1), Top-8, CEM and physical costs."""
from dataclasses import replace
import time
import numpy as np
import torch
from wm_elite_mppi.local_mppi import WMEliteMPPI
from wm_elite_mppi.scoring import EliteWorldModelScorer
from Experiments.exp3.scoring.value import DecomposedValue
from Experiments.exp3.scoring.fusion import calibrated_weights,final_admission


def cpu(value):
    if torch.is_tensor(value):return value.detach().cpu().numpy().copy()
    return np.asarray(value).copy()


def clone_for(planner,options):
    old=planner.local_mppi
    # Tracking sampling is intentionally CPU; only learned inference is CUDA.
    # Using planner.device here changes Gaussian RNG algorithms/state formats.
    cls=CoordinatedMPPI
    if 'physical_cost_weights' in options:
        from Experiments.exp3_physical_rules.planner import WeightedRulesMPPI
        cls=WeightedRulesMPPI
    elif 'joint_objective' in options:
        from Experiments.exp3_weight_search.objective import JointTrackingMPPI
        cls=JointTrackingMPPI
    return cls(planner.evaluator,planner.mppi_cfg,horizon=old.horizon,
        action_dim=old.action_dim,device=old.device,options=options)


class CoordinatedMPPI(WMEliteMPPI):
    def __init__(self,evaluator,cfg,*,horizon,action_dim,device,options):
        self.options=dict(options);weight=float(options.get('weight',0.))
        if options.get('elite_enabled',True) is False:weight=0.
        super().__init__(evaluator,cfg,horizon=horizon,action_dim=action_dim,device=device,
            wm_cfg=dict(weight=weight,include_terminal_q=float(options.get('kappa',0.))!=0.,
                min_score_std=.01,relative_std_floor=.001))
        self.scorer=DecomposedValue(evaluator,5,options.get('kappa',0.),options.get('eta',0.),
            capture_q=float(options.get('kappa',0.))!=0.) if evaluator is not None else None
        if evaluator is not None and options.get('fusion','original')=='original' and float(options.get('kappa',0.)) in (0.,1.) and not options.get('eta',0.):
            self.scorer=EliteWorldModelScorer(evaluator,5,include_terminal_q=bool(options.get('kappa',0.)))
        self.audit_enabled=False;self.audit=[];self.final_audit={};self.result=None

    @torch.no_grad()
    def plan(self,*args,**kwargs):
        self.audit=[];self.final_audit={}
        result=super().plan(*args,**kwargs)
        final=self._capture.last
        if self.audit_enabled:
            self.final_audit=dict(parameters={k:cpu(v) for k,v in result.selection_candidates.items()},
                evaluation={k:cpu(v) for k,v in final.items()},selected=int(result.metrics['selected_source_code']),
                selected_action=cpu(result.action),initial_generator=cpu(self.last_inputs['generator_state']),
                initial_mean=cpu(result.initial_mean),final_mean=cpu(result.final_mean),
                initial_std=cpu(result.initial_std),final_std=cpu(result.final_std))
        extra=0.;extra_count=0
        if self.options.get('final_value',False) and result.metrics['native_search_active'] and self.options.get('reliable',False):
            start=time.perf_counter();extra_count=3
            applied=args[1].new_tensor(final['applied_actions']) if len(args)>1 else kwargs['baseline'].new_tensor(final['applied_actions'])
            values=self.scorer(self._z0,applied,task=self._task)['scores']
            old=int(result.metrics['selected_source_code'])
            admitted=final_admission(final,old,cost_tolerance=self.options['physical_tolerance'])
            physical=values.new_tensor(final['score']);weights=values.new_tensor([1.,0.,0.])
            _,gate=calibrated_weights(physical,values,weights,beta=1.,options=self.options)
            if gate['applied'] and int(np.sum(admitted))>1 and torch.isfinite(values).all():
                advantage=((values-values[old])/float(self.options['value_scale'])).clamp(-2,2)
                score=physical+float(self.options.get('weight',.5))*advantage
                score[~torch.as_tensor(admitted,device=score.device)]=-torch.inf
                selected=int(score.argmax())
                if values[selected]-values[old]<=float(self.options['noise_floor']):selected=old
                if selected!=old:
                    names=['baseline','mean','best_elite'];sequence=result.selection_candidates[names[selected]].clone()
                    sequence[:5]=sequence.new_tensor(final['applied_actions'][selected])
                    baseline=self.last_inputs['baseline'];delta=sequence[0]-baseline[0]
                    metrics=dict(result.metrics,selected_source_code=float(selected),baseline_selected=float(selected==0),
                        first_action_delta_norm=float(delta.norm()),first_steer_delta=float(delta[0]),first_throttle_delta=float(delta[1]),
                        tracking_cost_selected=float(-final['score'][selected]),
                        tracking_error_selected=float(final['terminal_tracking_error'][selected]))
                    consequence=dict(result.selected_consequence,positions=final['states'][selected,:,:2])
                    result=replace(result,action=sequence[0],selected_sequence=sequence,metrics=metrics,
                        baseline_selected=selected==0,selected_consequence=consequence,planning_mode='baseline' if selected==0 else 'tracking')
            extra=1000*(time.perf_counter()-start)
        result.metrics.update(exp3_extra_final_wm_ms=extra,exp3_extra_final_wm_candidates=float(extra_count),
            exp3_local_planning_ms=result.metrics['planning_time_ms']+extra,
            local_planning_time_ms=result.metrics['planning_time_ms']+extra)
        self.result=result
        return result

    def _update_distribution(self,actions,values):
        indices,elite,pw=self._elite_weights(values)
        physical=self._capture.last
        if self.options.get('fusion','original')=='original' or self.wm_weight==0:
            mean,std,out=super()._update_distribution(actions,values)
        else:
            started=time.perf_counter();selected=actions[indices]
            prediction=self.scorer(self._z0,actions.new_tensor(physical['applied_actions'])[indices],task=self._task)
            scores=prediction['scores'].to(values)
            beta=self.temperature if self.temperature_definition=='inverse' else 1/self.temperature
            weights,info=calibrated_weights(elite,scores,pw,beta=beta,options=self.options)
            mean=(weights[:,None,None]*selected).sum(0)
            std=(weights[:,None,None]*(selected-mean[None]).square()).sum(0).sqrt().clamp(self.min_std_vector,self.max_std_vector)
            pm=(pw[:,None,None]*selected).sum(0)
            ps=(pw[:,None,None]*(selected-pm[None]).square()).sum(0).sqrt().clamp(self.min_std_vector,self.max_std_vector)
            self.records.append(dict(elite_indices=indices.tolist(),physical_weights=pw.tolist(),joint_weights=weights.tolist(),
                wm_scores=cpu(scores).tolist(),wm_candidates=len(indices),wm_rollout_ms=1000*(time.perf_counter()-started),
                weight_l1=float((weights-pw).abs().sum()),mean_update_l2=float((mean-pm).norm()),std_update_l2=float((std-ps).norm()),
                first_steer_update_abs=float((mean[0,0]-pm[0,0]).abs()),score_std=float(scores.std(unbiased=False)),
                applied=float(info['applied']),fallback=float(not info['applied']),reason=info['reason'],prefix_reward_mean=float(prediction['prefix_reward'].mean()),
                lambda_effective=info['lambda_effective']))
            out=elite
        if self.audit_enabled:
            self.audit.append(dict(indices=cpu(indices),parameters=cpu(actions[indices]),physical_scores=cpu(elite),
                applied_actions=cpu(physical['applied_actions'][cpu(indices)]),physical_states=cpu(physical['states'][cpu(indices)]),
                components={k:cpu(v[cpu(indices)]) for k,v in physical.items() if k not in ['states','applied_actions']},
                physical_weights=cpu(pw),hybrid_weights=np.asarray(self.records[-1]['joint_weights']),mean=cpu(mean),std=cpu(std)))
        return mean,std,out
