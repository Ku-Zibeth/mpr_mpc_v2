import numpy as np
from shapely.geometry import shape
from matplotlib.patches import Polygon as MPolygon,Circle
from Experiments.common.geometry_metrics import corners

def road(ax,geometry):
    geo=shape(geometry['all_road']);parts=[geo] if geo.geom_type=='Polygon' else geo.geoms
    for polygon in parts:
        ax.add_patch(MPolygon(np.asarray(polygon.exterior.coords),facecolor='#ECECEC',edgecolor='#999999',lw=.5,zorder=0))
        for hole in polygon.interiors:ax.add_patch(MPolygon(np.asarray(hole.coords),facecolor='white',edgecolor='#999999',lw=.4,zorder=0))
    for line in geometry['centerlines']:
        p=np.asarray(line);ax.plot(p[:,0],p[:,1],color='#C7BA7B',lw=.45,ls='--',zorder=1)
    for actor in geometry.get('static_obstacles',[]):actor_patch(ax,actor)
    ax.set_aspect('equal',adjustable='box');ax.set_xlabel('World X (m)');ax.set_ylabel('World Y (m)')

def actor_patch(ax,a,color='#555555',alpha=.8):
    if a.get('shape')=='circle':patch=Circle((a['x'],a['y']),a['radius'],color=color,alpha=alpha)
    else:patch=MPolygon(corners([a['x'],a['y'],a['heading']],a['length'],a['width']),facecolor=color,edgecolor=color,alpha=alpha,lw=.6)
    ax.add_patch(patch)

def inset(ax,geometry,trajectories,center,bounds):
    child=ax.inset_axes(bounds);road(child,geometry)
    for xy,color,label in trajectories:child.plot(xy[:,0],xy[:,1],color=color,lw=1.2)
    child.set_xlim(center[0]-9,center[0]+9);child.set_ylim(center[1]-9,center[1]+9)
    child.set_aspect('equal',adjustable='box');child.set_xlabel('');child.set_ylabel('');child.tick_params(labelsize=6)
    ax.indicate_inset_zoom(child,edgecolor='.35',alpha=.7)
