"""Strict pre/post alignment and raw measured geometry, independent of the cost."""
import numpy as np
from Experiments.common.io import clean,state,path_record
from Experiments.common.geometry_metrics import project_local,reference_pose,wrap

MPPI_FIELDS=('tracking_error_baseline','tracking_error_selected','tracking_cost_baseline','tracking_cost_selected',
    'tracking_gain','native_baseline_clearance','native_selected_clearance','native_search_active',
    'native_baseline_risk','native_selected_risk','tracking_road_cost','tracking_obstacle_cost',
    'first_steer_delta','first_throttle_delta','wm_elite_updates','wm_evaluated_candidates',
    'wm_elite_applied','wm_elite_weight_l1','wm_elite_mean_update_l2','wm_elite_std_update_l2',
    'wm_elite_score_std','wm_elite_rollout_ms','wm_elite_weight','wm_elite_terminal_q',
    'baseline_selected','planning_time_ms','local_planning_time_ms')

class Recorder:
    def __init__(self,dt=.1):self.dt=dt;self.previous_acceleration=None;self.previous_arc=0.

    def row(self,env,pre,plan,command,applied,info,reward,done,geometry,*,scene,method,step,
            perturbation,planning_ms,reference=None,fixed=False,selected_sequence=None,predicted_xy=None,metrics=None):
        post=state(env.unwrapped_metadrive.agent)
        if reference is None:reference=path_record(plan.refined_path)
        span=max(2.,pre['speed_mps']*self.dt*2+1.)
        projection=project_local([post['x'],post['y']],reference['xy'],
            previous_s=self.previous_arc if fixed else 0.,window=span)
        self.previous_arc=projection['arc']
        reference_t=step*self.dt if fixed else self.dt
        pose=reference_pose(reference,reference_t)
        actors=geometry.actors()
        actual=geometry.measure([post['x'],post['y'],post['heading']],post['length'],post['width'],actors)
        planned=geometry.measure(pose,post['length'],post['width'],actors)
        dv=np.array([post['velocity_x']-pre['velocity_x'],post['velocity_y']-pre['velocity_y']])/self.dt
        mid=pre['heading']+float(wrap(post['heading']-pre['heading']))/2
        acceleration=np.array([dv@[np.cos(mid),np.sin(mid)],dv@[-np.sin(mid),np.cos(mid)]])
        jerk=(acceleration-self.previous_acceleration)/self.dt if self.previous_acceleration is not None else [None,None]
        self.previous_acceleration=acceleration
        crash=any(bool(info.get(k,False)) for k in ('crash','crash_vehicle','crash_object','crash_building','crash_human','crash_sidewalk'))
        mp=bool(plan.stage.use_mppi) if plan is not None else method=='B_mpr_mpc_lambda0p5_q'
        m=metrics if metrics is not None else plan.metrics
        diagnostic={key:(m.get('mppi/'+key) if mp else None) for key in MPPI_FIELDS}
        nominal=np.asarray(plan.refined_actions[0].detach().cpu()) if plan is not None else np.asarray(perturbation['nominal_action'])
        selected_sequence=selected_sequence if selected_sequence is not None else (clean(plan.debug['selected_mppi_actions']) if mp else None)
        prediction=predicted_xy if predicted_xy is not None else (clean(plan.debug.get('final_mppi_xy')) if mp else None)
        nav=env.unwrapped_metadrive.agent.navigation
        result=dict(scenario_seed=scene,episode_seed=(20261127+scene)%2**32,method=method,step=step,
            episode_id=f"{method}:{scene}:{perturbation.get('kind','nominal')}:{perturbation.get('severity',0)}:{perturbation.get('noise_repeat_seed',1)}",
            pre_time=(step-1)*self.dt,post_time=step*self.dt,simulation_time=step*self.dt,
            map_type=type(env.unwrapped_metadrive.agent.lane).__name__,route_id=list(nav.checkpoints),
            pre=pre,post=post,ego_x=post['x'],ego_y=post['y'],ego_heading=post['heading'],ego_speed_mps=post['speed_mps'],
            ego_velocity_x=post['velocity_x'],ego_velocity_y=post['velocity_y'],ego_length=post['length'],ego_width=post['width'],
            yaw_rate=float(wrap(post['heading']-pre['heading']))/self.dt,
            longitudinal_acceleration=float(acceleration[0]),lateral_acceleration=float(acceleration[1]),
            longitudinal_jerk=jerk[0],lateral_jerk=jerk[1],
            nominal_steering=float(nominal[0]),nominal_throttle_brake=float(nominal[1]),
            selected_steering=float(command[0]),selected_throttle_brake=float(command[1]),
            applied_steering=float(applied[0]),applied_throttle_brake=float(applied[1]),
            simulator_reported_action=post['previous_action'],
            action_mapping_verified=bool(np.allclose(post['previous_action'],applied,atol=1e-6)),
            steering_rate=(float(applied[0])-float(pre['previous_action'][0]))/self.dt,
            throttle_brake_rate=(float(applied[1])-float(pre['previous_action'][1]))/self.dt,
            first_action_delta=float(np.linalg.norm(np.asarray(command)-nominal)) if mp else None,
            mppi_correction_magnitude=float(np.linalg.norm(np.asarray(command)-nominal)) if mp else None,
            mppi_abs_steering_correction=abs(float(command[0])-float(nominal[0])) if mp else None,
            mppi_first_action_changed=bool(np.linalg.norm(np.asarray(command)-nominal)>1e-6) if mp else None,
            mppi_search_active=diagnostic['native_search_active'] if mp else None,
            mppi_baseline_selected=diagnostic['baseline_selected'] if mp else None,
            actual_lateral_tracking_error=projection['lateral'],actual_heading_tracking_error_deg=float(np.degrees(wrap(post['heading']-projection['heading']))),
            projected_arc=projection['arc'],projection_segment=projection['segment'],reference_time=reference_t,
            reference_pose=pose,reference_trajectory=reference,
            actual_min_obstacle_clearance=actual['obstacle_clearance'],actual_min_vehicle_clearance=actual['vehicle_clearance'],
            actual_road_boundary_clearance=actual['road_clearance'],actual_min_body_clearance=actual['body_clearance'],
            actual_min_ttc=info.get('risk_field_min_ttc'),reference_geometry_risk=planned['geometry_risk'],
            execution_geometry_risk=actual['geometry_risk'],planning_execution_risk_gap=actual['geometry_risk']-planned['geometry_risk'],
            reference_geometry_unsafe=planned['unsafe'],execution_geometry_unsafe=actual['unsafe'],
            reference_safe_execution_unsafe=bool(not planned['unsafe'] and actual['unsafe']),
            reference_unsafe_execution_unsafe=bool(planned['unsafe'] and actual['unsafe']),
            actors=actors,collision=crash,out_of_road=bool(info.get('out_of_road',False)),
            collision_vehicle=bool(info.get('crash_vehicle',False)),collision_object=bool(info.get('crash_object',False)),
            collision_sidewalk=bool(info.get('crash_sidewalk',False)),
            route_completion=float(info.get('route_completion',0)),environment_reward=float(reward),safety_cost=float(info.get('cost',0)),
            done=bool(done),terminated=bool(info.get('terminated',False)),truncated=bool(info.get('truncated',False)),
            end_reason=str(info.get('end_reason','')),native_success=bool(info.get('success',False)),
            command_action=clean(command),applied_action=clean(applied),perturbation=perturbation,
            mppi_prediction_trajectory=prediction,mppi_selected_sequence=selected_sequence,
            total_planning_ms=float(planning_ms),mppi=diagnostic,
            planning_phase_timings={key:value for key,value in m.items() if key.startswith('mpr/') and key.endswith(('_ms','_cpu_wall_ms'))},
            wm_predicted_return=float(plan.metrics.get('mpr/coarse_value',float('nan'))) if plan is not None else None)
        result['wm_predicted_return_definition']='coarse nominal WM consequence; not an H1 actual-return prediction'
        result['wm_elite_iteration_diagnostics']=clean(plan.debug.get('mppi_iterations')) if plan is not None and mp else None
        if plan is not None:
            result.update(lattice_reference=path_record(plan.coarse_path),target_d=reference['target_d'],target_speed=reference['target_speed'],
                trajectory_horizon=reference['horizon'],requested_delta_d=float(plan.requested_physical_residual[0]),
                requested_delta_v=float(plan.requested_physical_residual[1]),effective_delta_d=float(plan.residual[0]),
                effective_delta_v=float(plan.residual[1]),trajectory_generated=bool(plan.residual_valid),
                lattice_fallback=not bool(plan.residual_valid),fallback_reason=plan.fallback_reason,
                sac_nominal_sequence=clean(plan.refined_actions))
        return clean(result)


def summarize(rows):
    def finite(key):return np.asarray([r[key] for r in rows if r.get(key) is not None and np.isfinite(r[key])],float)
    def mean(key):
        x=finite(key);return float(x.mean()) if len(x) else None
    def rms(key):
        x=finite(key);return float(np.sqrt(np.mean(x*x))) if len(x) else None
    result={}
    for key,prefix in [('actual_lateral_tracking_error','lateral_error'),('actual_heading_tracking_error_deg','heading_error'),
                       ('steering_rate','steering_rate'),('lateral_acceleration','lateral_acceleration'),
                       ('lateral_jerk','lateral_jerk'),('longitudinal_jerk','longitudinal_jerk')]:
        x=finite(key);result[prefix+'_rms']=rms(key)
        result[prefix+'_mae']=float(np.mean(abs(x))) if len(x) else None
        result[prefix+'_p95_abs']=float(np.percentile(abs(x),95)) if len(x) else None
        result[prefix+'_max_abs']=float(abs(x).max()) if len(x) else None
    for key,prefix in [('actual_min_body_clearance','body_clearance'),('actual_min_vehicle_clearance','vehicle_clearance'),
                       ('actual_min_obstacle_clearance','obstacle_clearance'),('actual_road_boundary_clearance','road_clearance')]:
        x=finite(key);result[prefix+'_minimum']=float(x.min()) if len(x) else None
        result[prefix+'_p5']=float(np.percentile(x,5)) if len(x) else None
        result[prefix+'_unsafe_exposure']=float(np.mean(x<0)) if len(x) else None
    for key in ['planning_execution_risk_gap','reference_safe_execution_unsafe','reference_unsafe_execution_unsafe',
                'ego_speed_mps','total_planning_ms','mppi_first_action_changed','mppi_abs_steering_correction']:
        result['mean_'+key]=mean(key)
    result['positive_risk_gap_exposure']=float(np.mean([r['planning_execution_risk_gap']>0 for r in rows]))
    result['unsafe_exposure']=float(np.mean([r['execution_geometry_unsafe'] for r in rows]))
    times=finite('total_planning_ms')
    for q in [50,95,99]:result[f'total_planning_p{q}_ms']=float(np.percentile(times,q))
    result['planning_over100ms_fraction']=float(np.mean(times>100))
    result['collision_vehicle']=any(r['collision_vehicle'] for r in rows)
    result['collision_object']=any(r['collision_object'] for r in rows)
    result['collision_sidewalk']=any(r['collision_sidewalk'] for r in rows)
    event=next((r for r in rows if r['collision'] or r['out_of_road']),None)
    result['reference_unsafe_at_first_native_event']=event['reference_geometry_unsafe'] if event else None
    result['reference_safe_execution_unsafe_at_first_native_event']=event['reference_safe_execution_unsafe'] if event else None
    active=[r for r in rows if r['mppi']['native_search_active'] is not None and r['mppi']['native_search_active']>0]
    for name in MPPI_FIELDS:
        values=[r['mppi'][name] for r in rows if r['mppi'].get(name) is not None and np.isfinite(r['mppi'][name])]
        result['mppi_'+name+'_mean']=float(np.mean(values)) if values else None
        act=[r['mppi'][name] for r in active if r['mppi'].get(name) is not None and np.isfinite(r['mppi'][name])]
        result['mppi_'+name+'_active_mean']=float(np.mean(act)) if act else None
    mt=[r['mppi'].get('local_planning_time_ms') for r in rows if r['mppi'].get('local_planning_time_ms') is not None]
    for q in [50,95,99]:result[f'mppi_p{q}_ms']=float(np.percentile(mt,q)) if mt else None
    return result
