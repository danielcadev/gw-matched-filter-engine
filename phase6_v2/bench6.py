"""18 serial, balanced, fresh processes. Keep interrupted attempts for inspection."""
from pathlib import Path
import os,select,subprocess,sys,time,resource
from time import perf_counter as now
from timing import monitor
from admission import wait_for_memory
from summary import save,load
V=Path('phase6_v2')
def order():
    kinds=['v2','gpu','cpu']
    for r in range(3):
        for label in ('150914','190412'):
            for kind in kinds[r:]+kinds[:r]:
                yield label,r+1,kind
def main():
    assert __debug__ and os.sched_getaffinity(0)=={5,6}
    for name in ('PLAN.sha256','code.sha256'):
        subprocess.run(['sha256sum','-c','--quiet',V/name],check=True)
    for label,rep,kind in order():
        tag=f'{label}-{rep}-{kind}'
        out=V/'runs'/tag
        if (out/'time.json').exists():
            assert load(out/'time.json')['rc']==0
            continue
        if out.exists():
            out.rename(V/'runs'/f'interrupted-{tag}-{time.time_ns()}')
        wait_for_memory(3300)
        if kind!='cpu':
            while True:
                sample=monitor()
                if sample['mem_info_vram_total']-sample['mem_info_vram_used']>5*2**30:break
                print('Waiting for VRAM',tag,flush=True)
                time.sleep(10)
        out.mkdir()
        args=[str(V/'search6.py'),label,kind,str(out)]
        if label=='150914' and kind!='v2':
            args=(['phase5/search5.py','device'] if kind=='gpu' else ['phase4/search.py','cpu'])+['1000',str(out)]
        cmd=['taskset','-c','5,6',sys.executable,'-u',*args]
        samples=[monitor()]
        print('START',tag,samples[0]['utc'],flush=True)
        with (out/'stdout.log').open('w') as log:
            cpu=time.process_time()
            usage=resource.getrusage(resource.RUSAGE_CHILDREN)
            t=now()
            p=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
            fd=os.pidfd_open(p.pid)
            try:
                while not select.select([fd],[],[],2)[0]:
                    samples.append(monitor())
                rc=p.wait()
                wall=now()-t
            finally:
                os.close(fd)
            after=resource.getrusage(resource.RUSAGE_CHILDREN)
        samples.append(monitor())
        info=dict(label=label,rep=rep,kind=kind,rc=rc,command=cmd,wall_s=wall,filters=450000,
            cpu_s=(after.ru_utime-usage.ru_utime)+(after.ru_stime-usage.ru_stime),monitor_cpu_s=time.process_time()-cpu,
            os_tick_hz=os.sysconf('SC_CLK_TCK'),samples=samples)
        if rc:
            save(out/'failure.json',info)
            print((out/'stdout.log').read_text()[-2000:],flush=True)
            raise RuntimeError(tag,rc)
        s=load(out/'stages.json')
        assert 0<s['data_to_far_s']<=wall and s['post_s']>0
        save(out/'time.json',info)
        print('DONE',tag,samples[-1]['utc'],'wall',round(wall,4),'s, post',round(s['post_s'],4),'s',flush=True)
    print('18 complete',flush=True)
if __name__=='__main__':main()
