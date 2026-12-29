"""Run freshly launched, pinned H1 and L1 workers. Only the filter loop is timed."""
import json,sys,os,subprocess,resource,time,shutil,platform
from pathlib import Path
from time import perf_counter as now
D=Path('bench')
DETS={'H1':5,'L1':6}
def dump(d):
    print(json.dumps(d,allow_nan=False),flush=True)

def worker(kind,bits,k,det):
    from admission import wait_for_memory
    wait_for_memory(2250 if k==1000 else 1250)
    start=now()
    assert os.sched_getaffinity(0)=={DETS[det]}
    assert os.getenv('OMP_NUM_THREADS')==os.getenv('OPENBLAS_NUM_THREADS')=='1'
    import numpy as np
    from engines import weights,prepare_bank,prepare_x,engine,pycbc_cpu
    if kind=='pycbc':
        pycbc_cpu()
        import pycbc.filter.matchedfilter
    cold=now()-start
    load=now()
    bank=np.load('hour/bank.npy',mmap_mode='r')[:k]
    p=np.load(f'hour/{det}_psd.npy')
    x=np.load(f'hour/{det}_frames.npy',mmap_mode='r')
    b=5 if k==15 else 8
    norm=weights(bank,p)
    h=prepare_bank(bank,norm,bits)
    data=prepare_x(x,p,bits)
    del bank,x
    weighted=now()-load
    plan_start=now()
    e=engine(kind,h,b)
    setup=now()-plan_start
    assert len(data)==225
    def run(frames):
        total=0j
        for row in frames:
            e.x[:]=row
            for i in range(k//b):
                out=e.execute(i)
                # Touch one complex central sample from every template.
                total+=complex(out[:,16384].sum(dtype=np.complex128))
        return [total.real,total.imag]
    warm=now()
    w=run(data[:2])
    wtime=now()-warm
    meta=dict(implementation=kind,bits=bits,templates=k,detector=det,cpu=DETS[det],
        threads=len(os.listdir('/proc/self/task')),pid=os.getpid(),batch=b,
        imports_s=cold,read_weight_s=weighted,plan_s=setup,warmup_s=wtime,
        warm_frames=2,warm_checksum=w,RSS_before_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    assert meta['threads']==1,meta
    dump(meta)
    assert sys.stdin.readline().strip()=='go'
    usage=time.process_time()
    t0=now()
    checksum=run(data)
    t1=now()
    cpu=time.process_time()-usage
    r=resource.getrusage(resource.RUSAGE_SELF)
    dump(dict(start=t0,end=t1,wall_s=t1-t0,cpu_s=cpu,process_util=cpu/(t1-t0),
           filters=k*len(data),per_s=k*len(data)/(t1-t0),checksum=checksum,
           peak_RSS_KiB=r.ru_maxrss,threads_end=len(os.listdir('/proc/self/task'))))

def sample():
    mem={s.split(':')[0]:int(s.split()[1]) for s in Path('/proc/meminfo').read_text().splitlines()
         if s.startswith(('MemAvailable:','SwapFree:'))}
    lines=Path('/proc/stat').read_text().splitlines()
    ticks={s.split()[0]:list(map(int,s.split()[1:9])) for s in lines
           if s.split()[0] in ['cpu','cpu5','cpu6','cpu13','cpu14']}
    disk=shutil.disk_usage('.').free/2**30
    assert disk>105
    return dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),at=now(),
        load=os.getloadavg(),ticks=ticks,free_GiB=disk,**mem)

def experiment(kind,bits,k,rep):
    tag=f'{k}-{bits}-{kind}-{rep}'
    print('Starting',tag,flush=True)
    snap=[sample()]
    procs={d:subprocess.Popen(['taskset','-c',str(core),sys.executable,'benchmark.py',
            kind,str(bits),str(k),d],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
           for d,core in DETS.items()}
    try:
        workers={d:json.loads(p.stdout.readline()) for d,p in procs.items()}
        snap.append(sample())
        for p in procs.values():
            p.stdin.write('go\n')
            p.stdin.flush()
        while any(p.poll() is None for p in procs.values()):
            try:
                next(p for p in procs.values() if p.returncode is None).wait(timeout=3)
            except subprocess.TimeoutExpired:
                snap.append(sample())
        for d,p in procs.items():
            assert p.wait()==0
            workers[d].update(json.loads(p.stdout.readline()))
        snap.append(sample())
    finally:
        for p in procs.values():
            if p.poll() is None: p.terminate()
            p.wait()
    wall=max(r['end'] for r in workers.values())-min(r['start'] for r in workers.values())
    count=sum(r['filters'] for r in workers.values())
    r=dict(tag=tag,repetition=rep,wall_s=wall,per_s=count/wall,filters=count,workers=workers,
           sampling=snap,os_tick_hz=os.sysconf('SC_CLK_TCK'))
    (D/(tag+'.json')).write_text(json.dumps(r,indent=2)+'\n')
    print(tag,'wall',wall,'rate',count/wall,flush=True)

def suite():
    subprocess.run(['sha256sum','-c','PLAN.sha256'],check=True)
    D.mkdir(exist_ok=True)
    host=dict(platform=platform.platform(),cpu=next(x for x in Path('/proc/cpuinfo').read_text().splitlines()
              if x.startswith('model name')),python=sys.version,affinity=DETS,nice=os.nice(0),
              governor=Path('/sys/devices/system/cpu/cpu5/cpufreq/scaling_governor').read_text().strip())
    (D/'host.json').write_text(json.dumps(host,indent=2)+'\n')
    for k in (15,1000):
        for rep in (1,2,3):
            for bits in ((64,32) if rep!=2 else (32,64)):
                order=('pycbc','cpp') if (rep+(bits==32))%2 else ('cpp','pycbc')
                for kind in order:
                    experiment(kind,bits,k,rep)
if __name__=='__main__':
    if len(sys.argv)==1:
        suite()
    else:
        _,kind,bits,k,det=sys.argv
        worker(kind,int(bits),int(k),det)
