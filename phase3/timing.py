"""Two pinned detector processes per run. The GPU is shared. No timing overlap with CPU."""
import hashlib,json,os,resource,sys,subprocess,time
from pathlib import Path
from time import perf_counter as now
from benchmark import DETS,dump,sample
from admission import wait_for_memory
B=Path('phase3/bench')
device=Path('/sys/class/drm/renderD128/device')

def monitor():
    s=sample()
    for key in ('gpu_busy_percent','mem_info_vram_used','mem_info_vram_total'):
        s[key]=int((device/key).read_text())
    return s

def worker(kind,bits,k,det):
    assert os.sched_getaffinity(0)=={DETS[det]}
    t=now()
    import numpy as np
    from engines import weights,prepare_bank,prepare_x,engine
    from gpu import GPU
    cold=now()-t
    t=now()
    bank=np.load('hour/bank.npy',mmap_mode='r')[:k]
    p=np.load(f'hour/{det}_psd.npy')
    x=np.load(f'hour/{det}_frames.npy',mmap_mode='r')
    b=5 if k==15 else 8
    h=prepare_bank(bank,weights(bank,p),bits)
    data=prepare_x(x,p,bits)
    del x,bank
    assert len(data)==225
    prepared=now()-t
    hashes=[hashlib.sha256(arr).hexdigest() for arr in (h,data)]
    t=now()
    e=engine('cpp',h,b) if kind=='cpp' else GPU(h,b)
    setup=now()-t
    def run(frames):
        total=0j
        for row in frames:
            if kind=='cpp':e.x[:]=row
            else:e.upload(row)
            if kind=='compact':
                out=e.compact().reshape(-1,b)
                for group in out:total+=complex(group.sum(dtype=np.complex128))
            else:
                for i in range(k//b):
                    z=e.execute(i)
                    total+=complex(z[:,16384].sum(dtype=np.complex128))
        return [total.real,total.imag]
    t=now()
    warm=run(data[:2])
    warmup=now()-t
    masks=[Path(f'/proc/self/task/{tid}/status').read_text().split('Cpus_allowed_list:')[1].split()[0]
           for tid in os.listdir('/proc/self/task') if Path(f'/proc/self/task/{tid}/status').exists()]
    dump(dict(kind=kind,bits=bits,k=k,detector=det,cpu=DETS[det],threads=len(masks),affinity=masks,
              batch=b,imports_s=cold,read_weight_s=prepared,plan_upload_s=setup,warmup_s=warmup,
              gpu_bytes=getattr(e,'vram',0),warm_frames=2,warm_checksum=warm,sha256=hashes,
              bank_H2D_bytes=0 if kind=='cpp' else h.nbytes,
              timed_H2D_bytes=0 if kind=='cpp' else data.nbytes,
              timed_D2H_bytes={'cpp':0,'compact':1,'full':32768}[kind]*k*len(data)*data.itemsize))
    assert sys.stdin.readline().strip()=='go'
    cpu=time.process_time()
    t0=now()
    checksum=run(data)
    t1=now()
    used=time.process_time()-cpu
    dump(dict(start=t0,end=t1,wall_s=t1-t0,cpu_s=used,
           filters=k*len(data),per_s=k*len(data)/(t1-t0),checksum=checksum,
           peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    if kind!='cpp':e.close()

def measure(k,bits,kind,rep):
    tag=f'{k}-{bits}-{kind}-{rep}'
    path=B/(tag+'.json')
    wait_for_memory(2600 if k==1000 else 1600)
    print('Starting',tag,flush=True)
    snapshots=[monitor()]
    assert snapshots[0]['mem_info_vram_total']-snapshots[0]['mem_info_vram_used']>2**31
    procs={d:subprocess.Popen(['taskset','-c',str(core),sys.executable,__file__,
                kind,str(bits),str(k),d],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
           for d,core in DETS.items()}
    try:
        workers={d:json.loads(p.stdout.readline()) for d,p in procs.items()}
        snapshots.append(monitor())
        for p in procs.values():
            p.stdin.write('go\n');p.stdin.flush()
        while any(p.poll() is None for p in procs.values()):
            try:next(p for p in procs.values() if p.returncode is None).wait(timeout=.25)
            except subprocess.TimeoutExpired:snapshots.append(monitor())
        for d,p in procs.items():
            assert p.wait()==0
            workers[d].update(json.loads(p.stdout.readline()))
        snapshots.append(monitor())
    finally:
        for p in procs.values():
            if p.poll() is None:p.terminate()
            p.wait()
    wall=max(r['end'] for r in workers.values())-min(r['start'] for r in workers.values())
    count=sum(r['filters'] for r in workers.values())
    rec=dict(tag=tag,rep=rep,k=k,bits=bits,kind=kind,wall_s=wall,per_s=count/wall,filters=count,
             workers=workers,sampling=snapshots,os_tick_hz=os.sysconf('SC_CLK_TCK'))
    path.write_text(json.dumps(rec,indent=1,allow_nan=False)+'\n')
    print(tag,wall,count/wall,flush=True)
def suite():
    subprocess.run(['sha256sum','-c','phase3/PLAN.sha256'],check=True)
    for k in (15,1000):
        for rep in (1,2,3):
            for bits in ((64,32) if rep!=2 else (32,64)):
                order=('cpp','full','compact') if (rep+(bits==32))%2 else ('compact','full','cpp')
                for kind in order:
                    if '--resume' in sys.argv and (B/f'{k}-{bits}-{kind}-{rep}.json').exists():continue
                    measure(k,bits,kind,rep)
if __name__=='__main__':
    if len(sys.argv)<=2:suite()
    else:
        _,kind,bits,k,d=sys.argv
        worker(kind,int(bits),int(k),d)
