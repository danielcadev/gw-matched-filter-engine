"""One serial pass over the fixed intervals. Time fresh processes through FAR output."""
import os,resource,select,shutil,subprocess,sys,time
from time import perf_counter as now
from selection import W,M,read,save
from timing import monitor
from admission import wait_for_memory

def main():
    assert __debug__ and os.sched_getaffinity(0)=={5,6}
    for f in ('PLAN.sha256','search.sha256','inputs.sha256'):
        subprocess.run(['sha256sum','--check','--quiet',W/f],check=True)
    hours=read(M/'hours.json')
    assert len(hours)==24
    samples=[]
    for h in hours:
        i=h['id']
        out=W/'runs'/f'{i:02d}'
        if (out/'time.json').is_file():
            samples.append(read(out/'time.json'))
            continue
        if out.exists():out.rename(W/'runs'/f'interrupted-{i:02d}-{time.time_ns()}')
        assert shutil.disk_usage('.').free>205*2**30
        wait_for_memory(3600)
        s=monitor()
        while s['mem_info_vram_total']-s['mem_info_vram_used']<5*2**30:
            print('Waiting for available VRAM',flush=True)
            time.sleep(12)
            s=monitor()
        out.mkdir()
        log=[s]
        print('START',i,s['utc'],h['start_gps'],flush=True)
        with (out/'stdout.log').open('w') as f:
            u=resource.getrusage(resource.RUSAGE_CHILDREN)
            t=now()
            p=subprocess.Popen([sys.executable,'-u',str(W/'search.py'),str(i)],stdout=f,stderr=subprocess.STDOUT)
            fd=os.pidfd_open(p.pid)
            try:
                while not select.select([fd],[],[],2)[0]:
                    r=monitor()
                    assert r['free_GiB']>200
                    log.append(r)
                rc=p.wait()
                wall=now()-t
            finally:os.close(fd)
            v=resource.getrusage(resource.RUSAGE_CHILDREN)
        log.append(monitor())
        assert log[-1]['free_GiB']>200
        ti=dict(id=i,wall_s=wall,cpu_s=v.ru_utime+v.ru_stime-u.ru_utime-u.ru_stime,rc=rc,
                samples=log,filters=450000)
        if rc:
            save(out/'failure.json',ti)
            print((out/'stdout.log').read_text()[-2000:])
            raise RuntimeError(i,rc)
        assert read(out/'stages.json')['native']['slide_s']==1342120
        save(out/'time.json',ti)
        samples.append(ti)
        print('DONE',i,log[-1]['utc'],round(wall,4),'s, total',round(sum(r['wall_s'] for r in samples),4),
              's, free GiB',round(log[-1]['free_GiB'],2),flush=True)
    print('Complete',len(samples),'hours',sum(r['wall_s'] for r in samples),'s',flush=True)
if __name__=='__main__':main()
