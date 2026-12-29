"""Launch cold processes, time from launch to exit and sample the shared host."""
import argparse,json,sys,subprocess,os
from pathlib import Path
from time import perf_counter as now
from timing import monitor
from admission import wait_for_memory

D=Path('phase5')
def measure(kind,k,rep):
    name=f'{k}-{rep}-{kind}'
    path=D/'runs'/name
    if args.resume and (path/'timing.json').exists():
        print('Already recorded',name,flush=True)
        return
    path.mkdir(exist_ok=False)
    wait_for_memory(3000)
    samples=[monitor()]
    assert samples[0]['mem_info_vram_total']-samples[0]['mem_info_vram_used']>2**31
    print('Start',name,samples[0]['utc'],flush=True)
    with (D/'logs'/name).open('w') as f:
        t0=now()
        p=subprocess.Popen(['taskset','-c','5,6',sys.executable,'-u','phase5/search5.py' if kind=='device' else 'phase4/search.py',kind,str(k),str(path)],stdout=f,stderr=subprocess.STDOUT)
        while True:
            try:
                rc=p.wait(timeout=2)
                break
            except subprocess.TimeoutExpired:samples.append(monitor())
        t1=now()
    samples.append(monitor())
    if rc:
        print((D/'logs'/name).read_text(),flush=True)
        raise RuntimeError((name,rc))
    s=json.loads((path/'stages.json').read_text())
    w=[json.loads((path/f'{d}.json').read_text()) for d in ('H1','L1')]
    assert all(r['frames']==225 and r['blind_frames']==220 for r in w)
    timing=dict(name=name,kind=kind,rep=rep,k=k,wall_s=t1-t0,data_to_far_s=s['data_to_far_s'],
           launch_s=s['start']-t0,shutdown_s=t1-s['done'],cpu_s=s['parent_cpu_s']+sum(r['cpu_s'] for r in w),
           filters=450*k,per_s=450*k/(t1-t0),os_tick_hz=os.sysconf('SC_CLK_TCK'),samples=samples)
    (path/'timing.json').write_text(json.dumps(timing,indent=1)+'\n')
    print('End',name,'wall',round(t1-t0,3),'data to FAR',round(s['data_to_far_s'],3),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('cases',nargs='*')
    args=parser.parse_args()
    assert set(args.cases)<={f'{n}-{i}' for n in (15,1000) for i in (1,2,3)}
    for f in ('phase5/PLAN.sha256','phase5/code.sha256'):
        subprocess.run(['sha256sum','-c',f],check=True)
    order=['device','gpu','cpu']
    for k in (15,1000):
        for r in range(3):
            if args.cases and f'{k}-{r+1}' not in args.cases:continue
            for kind in order[r:]+order[:r]:
                measure(kind,k,r+1)
