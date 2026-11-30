"""Resume 600 dual-view GIFs with bounded concurrent rendering processes."""
from __future__ import annotations
import argparse,fcntl,hashlib,json,os,subprocess,sys,time
from pathlib import Path

BASE=Path(__file__).resolve().parent
METHODS=['TDMPC2','A_lattice','B_lattice_sac','C_lattice_mppi','D_lattice_sac_mppi','E_wm_elite_mppi']

def write(path,value):
    temp=path.with_name(path.name+'.tmp');temp.write_text(json.dumps(value,indent=2));temp.replace(path)

def progress(root):
    result={}
    for method in METHODS:
        path=root/method/'progress.json'
        row=json.loads(path.read_text()) if path.exists() else {}
        result[method]=dict(completed=row.get('completed',0),expected=100,
                           reference_mismatches=row.get('reference_mismatches',0))
    return result

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--jobs',type=int,default=2)
    ap.add_argument('--batch-size',type=int,default=5)
    ap.add_argument('--output-root',type=Path,default=BASE)
    ap.add_argument('--e-weight',type=float,choices=[.25,.5,1.],default=.5)
    ap.add_argument('--e-terminal-q',action='store_true')
    args=ap.parse_args()
    if not 1<=args.jobs<=2 or not 1<=args.batch_size<=100:ap.error('Use 1-2 GPU jobs and a positive batch <=100')
    if args.e_terminal_q and args.e_weight!=.5:ap.error('Only full-return lambda=.5 was previously evaluated')
    root=args.output_root.resolve();root.mkdir(parents=True,exist_ok=True)
    lock=(root/'.run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for method in METHODS:(root/method).mkdir(exist_ok=True)
    (root/'manager.pid').write_text(str(os.getpid())+'\n')
    expected=dict(methods=METHODS,e_weight=args.e_weight,e_terminal_q=args.e_terminal_q,
                  scenes=json.loads((BASE.parent/'scenarios/selected100.json').read_text()),
                  code_sha256={name:hashlib.sha256((BASE/name).read_bytes()).hexdigest() for name in ['worker.py','rendering.py']})
    marker=root/'run_manifest.json'
    if marker.exists() and json.loads(marker.read_text())!=expected:
        raise RuntimeError('Existing output uses another E variant or render protocol; choose another output-root')
    write(marker,expected)
    payload=expected['scenes'];scenes=payload['scenarios'] if isinstance(payload,dict) else payload
    def complete(method,scene):
        record=root/method/f'scene_{scene}.json'
        if not record.exists():return False
        data=json.loads(record.read_text())
        return (root/method/data['gif']).is_file()
    tasks=[dict(method=m,start=start,count=min(args.batch_size,100-start),attempt=0)
           for start in range(0,100,args.batch_size) for m in METHODS
           if not all(complete(m,scene) for scene in scenes[start:start+args.batch_size])]
    running=[];failures=[]
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
             PYTHONUNBUFFERED='1',SDL_VIDEODRIVER='dummy')
    env.setdefault('DISPLAY',':1')
    try:
        while tasks or running:
            for item in list(running):
                code=item['process'].poll()
                if code is None:continue
                running.remove(item);item['log'].close()
                task=item['task']
                if code:
                    if task['attempt']==0:
                        task['attempt']=1;tasks.append(task)
                        print('RETRY',task,'exit',code,flush=True)
                    else:
                        failures.append(dict(task,exit_code=code,log=str(item['path'])))
                else:print('BATCH DONE',task,flush=True)
            busy={x['task']['method'] for x in running}
            for task in list(tasks):
                if len(running)>=args.jobs:break
                if task['method'] in busy:continue
                tasks.remove(task)
                command=[sys.executable,'-u',str(BASE/'worker.py'),'--method',task['method'],
                         '--start-index',str(task['start']),'--count',str(task['count']),
                         '--output-root',str(root),'--e-weight',str(args.e_weight)]
                if args.e_terminal_q:command.append('--e-terminal-q')
                path=root/task['method']/f"batch_{task['start']:03d}_{task['count']:03d}.log"
                stream=path.open('a')
                process=subprocess.Popen(command,cwd=BASE.parent,env=env,stdin=subprocess.DEVNULL,
                                         stdout=stream,stderr=subprocess.STDOUT)
                running.append(dict(process=process,task=task,log=stream,path=path));busy.add(task['method'])
                print('START',task,'PID',process.pid,flush=True)
            counts=progress(root);total=sum(v['completed'] for v in counts.values())
            write(root/'status.json',dict(status='running',completed=total,expected=600,methods=counts,
                active=[dict(x['task'],pid=x['process'].pid,log=str(x['path'])) for x in running],
                pending_batches=len(tasks),failed_batches=failures))
            if running:time.sleep(3)
        counts=progress(root);total=sum(v['completed'] for v in counts.values())
        state='complete' if total==600 and not failures else 'incomplete'
        write(root/'status.json',dict(status=state,completed=total,expected=600,methods=counts,failed_batches=failures))
        print('FINISHED',state,total,'/600',flush=True)
        if state!='complete':raise SystemExit(1)
    finally:
        for item in running:
            item['process'].terminate()
            item['log'].close()

if __name__=='__main__':main()
