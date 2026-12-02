"""Plot all success-discordant real episodes from the retained-planner retest."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from Experiments.common.io import read_steps, save_json
from Experiments.plotting.road_renderer import road


def main(out):
    def load(path):
        return json.loads(path.read_text())
    scenes=load(out/'protocol.json')['scenes']
    data=[]
    for scene in scenes:
        dirs=[out/'closed'/method/str(scene) for method in ('Physical','Hybrid')]
        p,h=(load(d/'episode.json') for d in dirs)
        if p['final_success']==h['final_success']:
            continue
        data.append((scene,dirs,[p,h]))
    if not data:
        save_json(out/'success_discordant_scenes.json',[])
        return
    fig,axs=plt.subplots(len(data),2,figsize=(11,4*len(data)),squeeze=False)
    manifest=[]
    for (scene,dirs,episodes),(ax,zoom) in zip(data,axs):
        geometry=load(dirs[0]/'road.json')
        road(ax,geometry);road(zoom,geometry)
        for method,d,row,color in zip(('Physical','Hybrid'),dirs,episodes,('tab:blue','tab:orange')):
            trace=read_steps(d/'steps.jsonl.gz')
            pos=np.array([(t['ego_x'],t['ego_y']) for t in trace])
            for panel in (ax,zoom):
                panel.plot(pos[:,0],pos[:,1],color=color,label=f"{method}: {row['end_reason']}")
                panel.scatter(*pos[-1],color=color,marker='*' if row['final_success'] else 'X',s=55)
            if not row['final_success']:
                event=next((t for t in trace if t['out_of_road'] or t['collision']),trace[-1])
                x,y=event['ego_x'],event['ego_y']
                zoom.set(xlim=(x-13,x+13),ylim=(y-13,y+13),title='Near the first recorded failure event')
        ax.set_title(f'Scene {scene} | real closed-loop trajectories')
        ax.legend(fontsize=8)
        manifest.append(dict(scene=scene,physical_success=episodes[0]['final_success'],
            hybrid_success=episodes[1]['final_success'],physical_end=episodes[0]['end_reason'],
            hybrid_end=episodes[1]['end_reason']))
    fig.tight_layout()
    files=[]
    for ext in ('png','pdf','svg'):
        path=out/'figures'/f'figure6_success_discordant_cases.{ext}'
        fig.savefig(path,dpi=350,bbox_inches='tight');files.append(str(path.relative_to(out)))
    save_json(out/'success_discordant_scenes.json',manifest)
    record=load(out/'figure_manifest.json')
    record['figures']+= [x for x in files if x not in record['figures']]
    save_json(out/'figure_manifest.json',record)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output_dir',type=Path)
    main(p.parse_args().output_dir)
