import math
import torch


def calibrated_weights(physical,values,physical_weights,*,beta,options):
    """Use a development-frozen scale, never rescale tiny local noise to unit SD."""
    info=dict(applied=False,reason='unvalidated',lambda_effective=0.)
    if not options.get('reliable',False):return physical_weights,info
    scale=float(options['value_scale']);error=float(options['noise_floor'])
    if not math.isfinite(scale) or scale<=0 or not math.isfinite(error) or error<0:
        raise ValueError('Calibration must be finite, positive and development-only')
    if not torch.isfinite(values).all():return physical_weights,dict(info,reason='invalid_wm')
    spread=float(values.std(unbiased=False));floor=max(error,float(options.get('min_value_std',.01)),
        float(options.get('relative_std_floor',.001))*float(values.abs().mean()))
    if spread<=floor:return physical_weights,dict(info,reason='below_error_floor')
    gap=physical.max()-physical;reference=values[physical.argmax()]
    advantage=((values-reference)/scale).clamp(-float(options.get('clip',2.)),float(options.get('clip',2.)))
    confidence=1. if options.get('fusion')=='calibrated' else min(1.,max(0.,(spread-floor)/scale))
    proximity=torch.ones_like(values)
    if options.get('fusion')=='adaptive':
        tau=float(options['physical_scale'])
        if not math.isfinite(tau) or tau<=0:raise ValueError('Invalid frozen physical calibration')
        proximity=torch.exp(-gap/tau)
    lam=float(options.get('weight',.5))*confidence
    weights=torch.softmax(beta*(physical-physical.max())+lam*proximity*advantage,dim=0)
    return weights,dict(applied=True,reason='validated_calibrated',lambda_effective=lam,
        value_scale=scale,noise_floor=floor,value_std=spread)


def final_admission(evaluation,original,*,cost_tolerance):
    """No greater EACH predicted risk than baseline AND physical selection.

    This is an opt-in prediction constraint, not a real-world safety guarantee.
    """
    import numpy as np
    scores=np.asarray(evaluation['score']);valid=np.asarray(evaluation['finite']).copy()
    valid&=scores>=scores[original]-float(cost_tolerance)
    valid&=scores>=scores[0] # preserve original physical baseline acceptance
    for key in ['road_cost','obstacle_cost','native_line_cost']:
        x=np.asarray(evaluation[key]);valid&=x<=min(x[0],x[original])+1e-12
    if 'native_clearance' in evaluation:
        c=np.asarray(evaluation['native_clearance']);valid&=c>=min(c[0],c[original])-1e-12
    return valid
