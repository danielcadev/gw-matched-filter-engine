"""Launch cold processes, time from launch to exit and sample the shared host."""
import json,sys,subprocess,time,os
from pathlib import Path
from time import perf_counter as now
from timing import monitor
from admission import wait_for_memory

D=Path('phase4')
def measure(kind,k,rep):
    name=f'{k}-{rep}-{kind}'
    path=D/'runs'/name
    if '--resume' in sys.argv and (path/'timing.json').exists():
        print('Already recorded',name,flush=True)
        return
    path.mkdir(exist_ok=True)
    wait_for_memory(3000)
    samples=[monitor()]
    assert samples[0]['mem_info_vram_total']-samples[0]['mem_info_vram_used']>2**31
    print('Start',name,samples[0]['utc'],flush=True)
    with (D/'logs'/name).open('w') as f:
        t0=now()
        p=subprocess.Popen(['taskset','-c','5,6',sys.executable,'-u',str(D/'search.py'),kind,str(k),str(path)],stdout=f,stderr=subprocess.STDOUT)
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
    subprocess.run(['sha256sum','-c','phase4/PLAN.sha256'],check=True)
    for k in (15,1000):
        for rep in (1,2,3):
            for kind in (('cpu','gpu') if rep==2 else ('gpu','cpu')):
                measure(kind,k,rep)
