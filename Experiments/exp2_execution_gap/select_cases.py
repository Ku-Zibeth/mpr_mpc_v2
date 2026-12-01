"""Label pre-registered baseline-only origin slots; never select by MPPI gains."""
import json
import numpy as np
from Experiments.common.io import read_steps,atomic_csv,save_json

def label_origins(out,protocol):
    labels=[];cache={}
    for path in sorted((out/'exp2/origins').glob('*.json')):
        o=json.loads(path.read_text());source=o['telemetry_path']
        if source not in cache:cache[source]=read_steps(out/source)
        previous=cache[source][o['origin_step']-2]
        state=previous['post'];actors=previous['actors'];tags=[]
        xy=np.asarray(o['reference']['xy']);delta=np.diff(xy,axis=0);ds=np.linalg.norm(delta,axis=1)
        yaw=np.unwrap(np.arctan2(delta[:,1],delta[:,0]));valid=(ds[1:]+ds[:-1])>1e-5
        curvature=float(np.max(np.abs(np.diff(yaw)[valid])/(.5*(ds[1:]+ds[:-1])[valid]))) if valid.any() else 0.
        nearby=[a for a in actors if np.hypot(a['x']-state['x'],a['y']-state['y'])<protocol['geometry']['nearby_obstacle_distance_m']]
        static=[a for a in nearby if a['kind']=='obstacle']
        if curvature>=protocol['geometry']['curvature_threshold_per_m']:tags.append('curve')
        else:tags.append('straight')
        if static:tags.append('obstacle_bypass')
        if len(static)>1:tags.append('continuous_obstacles')
        road=previous['actual_road_boundary_clearance'];body=previous['actual_min_body_clearance']
        if road<protocol['geometry']['high_risk_clearance_m']:tags.append('near_road_boundary')
        n=np.array([-np.sin(state['heading']),np.cos(state['heading'])])
        sides=[np.dot([a['x']-state['x'],a['y']-state['y']],n) for a in nearby]
        if any(0<x<state['width']*2 for x in sides) and any(-state['width']*2<x<0 for x in sides):tags.append('narrow_passage')
        if o.get('physical_reference_risk_trigger'):tags.append('mppi_risk_trigger_region')
        risk='high' if body<protocol['geometry']['high_risk_clearance_m'] else 'medium' if body<protocol['geometry']['medium_risk_clearance_m'] else 'low'
        labels.append(dict(scenario=o['scenario'],origin_step=o['origin_step'],risk_stratum=risk,
            categories=';'.join(tags),curvature_per_m=curvature,road_clearance=road,body_clearance=body,
            rule='all pre-registered slots; labels use baseline-only pre-control state, never paired outcomes'))
    atomic_csv(out/'exp2/origin_categories.csv',labels)
    save_json(out/'exp2/origin_category_coverage.json',dict(origins=len(labels),
        unique_maps=len({r['scenario'] for r in labels}),
        strata={name:sum(r['risk_stratum']==name for r in labels) for name in ['low','medium','high']},
        selection_did_not_use_MPPI_gains=True))
