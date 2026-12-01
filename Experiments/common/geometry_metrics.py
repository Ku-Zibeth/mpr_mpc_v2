"""Measured world-coordinate body geometry; no learned/safety-filter scores."""
import math
import numpy as np
from shapely.geometry import Polygon,Point,mapping
from shapely.ops import unary_union
from env.road_boundary import BodyMarginRoadBoundary,_areas

def wrap(angle):return (np.asarray(angle)+np.pi)%(2*np.pi)-np.pi

def corners(pose,length,width):
    x,y,yaw=pose;c,s=np.cos(yaw),np.sin(yaw)
    return np.asarray([[x+a*length/2*c-b*width/2*s,y+a*length/2*s+b*width/2*c]
                       for a,b in [(1,1),(1,-1),(-1,-1),(-1,1)]])

def signed_body_distance(a,b):
    pa,pb=Polygon(a),Polygon(b)
    if not pa.intersects(pb):return float(pa.distance(pb))
    depths=[]
    for poly in (np.asarray(a),np.asarray(b)):
        for edge in np.roll(poly,-1,axis=0)-poly:
            normal=np.array([-edge[1],edge[0]]);normal/=np.linalg.norm(normal)
            aa=np.asarray(a)@normal;bb=np.asarray(b)@normal
            depths.append(min(aa.max()-bb.min(),bb.max()-aa.min()))
    return -float(max(0,min(depths)))

def project_local(point,xy,*,previous_s=0.,window=5.):
    """Continuous segment projection, restricted to neighboring arc coordinates."""
    p=np.asarray(xy,float);start=p[:-1];delta=np.diff(p,axis=0);length=np.linalg.norm(delta,axis=1)
    valid=length>1e-8;start=start[valid];delta=delta[valid];length=length[valid]
    if not len(length):raise ValueError('Reference has no nonzero segment')
    arc=np.r_[0.,np.cumsum(length)];lo=max(0,previous_s-window);hi=min(arc[-1],previous_s+window)
    eligible=(arc[:-1]<=hi)&(arc[1:]>=lo)
    t=np.sum((np.asarray(point)-start)*delta,axis=1)/length**2
    t=np.clip(t,np.maximum(0,(lo-arc[:-1])/length),np.minimum(1,(hi-arc[:-1])/length))
    q=start+t[:,None]*delta;dist=np.linalg.norm(q-point,axis=1);dist[~eligible]=np.inf
    i=int(np.argmin(dist));tangent=delta[i]/length[i];normal=np.array([-tangent[1],tangent[0]])
    return dict(lateral=float(np.dot(np.asarray(point)-q[i],normal)),arc=float(arc[i]+t[i]*length[i]),
        heading=float(np.arctan2(tangent[1],tangent[0])),point=q[i].tolist(),segment=i)

def reference_pose(reference,elapsed):
    xy=np.asarray(reference['xy']);times=np.asarray(reference.get('t',np.linspace(0,reference['horizon'],len(xy))))
    if len(times)!=len(xy) or elapsed>times[-1]+1e-8:raise ValueError('Reference does not cover comparison window')
    i=min(max(int(np.searchsorted(times,elapsed,side='right'))-1,0),len(xy)-2)
    f=np.clip((elapsed-times[i])/max(times[i+1]-times[i],1e-9),0,1);point=xy[i]+f*(xy[i+1]-xy[i])
    d=xy[i+1]-xy[i]
    return [float(point[0]),float(point[1]),float(np.arctan2(d[1],d[0]))]

class SceneGeometry:
    def __init__(self,env):
        self.env=env;v=env.unwrapped_metadrive.agent
        boundary=BodyMarginRoadBoundary();boundary.check(v,margin_m=0.)
        self.road=boundary._road  # same real route corridor, UNBUFFERED for measurement
        self.boundary=self.road.boundary

    def initial_fingerprint(self,exported=None):
        from evaluation_pairing import digest
        data=exported if exported is not None else self.export()
        actors=[{k:a[k] for k in ('kind','x','y','heading','length','width','shape','radius')} for a in self.actors()]
        return digest(dict(road=data['route_road'],actors=sorted(actors,key=lambda a:(a['kind'],a['x'],a['y']))))

    def actors(self):
        from metadrive.component.vehicle.base_vehicle import BaseVehicle
        result=[];ego=self.env.unwrapped_metadrive.agent
        for obj in self.env.unwrapped_metadrive.engine.get_objects().values():
            if obj is ego or not hasattr(obj,'position'):continue
            length,width=getattr(obj,'LENGTH',None),getattr(obj,'WIDTH',None)
            if length is None or width is None:continue
            if not np.isfinite([length,width]).all() or min(length,width)<=0:continue
            kind='vehicle' if isinstance(obj,BaseVehicle) else 'obstacle'
            # Exclude map/lane containers; traffic objects have a physical origin.
            if kind=='obstacle' and not ('traffic' in type(obj).__module__ or 'static_object' in type(obj).__module__):continue
            radius=getattr(obj,'RADIUS',None) if kind=='obstacle' else None
            result.append(dict(id=str(getattr(obj,'id',getattr(obj,'name',''))),kind=kind,type=type(obj).__name__,
                shape='circle' if radius is not None else 'obb',radius=float(radius) if radius is not None else None,
                x=float(obj.position[0]),y=float(obj.position[1]),heading=float(obj.heading_theta),
                length=float(length),width=float(width),velocity=np.asarray(getattr(obj,'velocity',[0,0]),float)[:2].tolist()))
        return result

    def measure(self,pose,length,width,actors):
        body=corners(pose,length,width);poly=Polygon(body)
        if self.road.covers(poly):road=float(poly.distance(self.boundary))
        else:
            samples=[]
            for a,b in zip(body,np.roll(body,-1,axis=0)):
                samples.extend(a+np.linspace(0,1,max(2,int(np.ceil(np.linalg.norm(b-a)/.1))+1))[:,None]*(b-a))
            road=-max(float(Point(p).distance(self.road)) for p in samples)
        distances={'vehicle':[],'obstacle':[]}
        for actor in actors:
            if actor.get('shape')=='circle':
                center=Point(actor['x'],actor['y'])
                distance=-(center.distance(poly.boundary)+actor['radius']) if poly.contains(center) else poly.distance(center)-actor['radius']
            else:
                other=corners([actor['x'],actor['y'],actor['heading']],actor['length'],actor['width'])
                distance=signed_body_distance(body,other)
            distances[actor['kind']].append(float(distance))
        vehicle=min(distances['vehicle']) if distances['vehicle'] else None
        obstacle=min(distances['obstacle']) if distances['obstacle'] else None
        available=[x for x in (vehicle,obstacle) if x is not None]
        nearest=min(available) if available else None
        def term(value):return math.exp(-max(value,0)/width)+max(-value,0)/width
        risk=term(road)+(term(nearest) if nearest is not None else 0.)
        return dict(vehicle_clearance=vehicle,obstacle_clearance=obstacle,road_clearance=road,
            body_clearance=min([road]+available),geometry_risk=float(risk),
            unsafe=bool(road<0 or any(x<=0 for x in available)))

    def export(self):
        native=self.env.unwrapped_metadrive;graph=native.agent.navigation.map.road_network.graph
        lanes=[];parts=[]
        for roads in graph.values():
            for group in roads.values():
                for lane in group:
                    if not hasattr(lane,'shapely_polygon'):continue
                    parts.extend(_areas(lane.shapely_polygon))
                    ds=np.linspace(0,float(lane.length),max(3,int(lane.length/1.)+1))
                    lanes.append(np.asarray([lane.position(d,0) for d in ds]).tolist())
        return dict(route_road=mapping(self.road),all_road=mapping(unary_union(parts)),centerlines=lanes,
                    static_obstacles=[a for a in self.actors() if a['kind']=='obstacle'],
                    coordinate_system='MetaDrive native world XY, metres; right-handed; no flip')
