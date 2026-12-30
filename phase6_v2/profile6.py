"""Profile the same 24 H1 frames across modes. Never use the held-out event to tune."""
from time import perf_counter as now
from pathlib import Path
import os,statistics
import numpy as np
import scipy.signal
from compare import make_bands
from engines import prepare_x,prepare_bank,weights
from hybrid6 import Hybrid
from phase2_compare import measure
from check5 import array,ok
from summary import load,save
from timing import monitor
from admission import wait_for_memory
V=Path('phase6_v2')
os.environ['OMP_NUM_THREADS']=os.environ['OPENBLAS_NUM_THREADS']='1'
def inputs(d='H1'):
    bank=np.load('hour/bank.npy',mmap_mode='r')
    psd=np.load(f'hour/{d}_psd.npy')
    h=prepare_bank(bank,weights(bank,psd),64)
    bands=[make_bands(v,psd) for v in bank]
    x=prepare_x(np.load(f'hour/{d}_frames.npy',mmap_mode='r'),psd,64)
    return h,bands,x
if __name__=='__main__':
    wait_for_memory(2700)
    h,bands,x=inputs()
    starts=load('hour/metadata.json')['valid'][:24]
    ref=array(Path('phase5/runs/1000-1-device/H1.bin'),'H1')
    ref=ref[ref['t']<(starts[-1]+24)*1024]
    results={}
    def profile(batch,mode,streams,limit=64):
        name=f'b{batch}-m{mode}-s{streams}-l{limit}'
        rec=results[name]=dict(times=[],samples=[monitor()])
        t=now()
        e=Hybrid(h,bands,batch,mode,streams,False,limit)
        rec.update(setup=now()-t,device_bytes=e.device_bytes,pinned_bytes=e.pinned_bytes)
        e.warm(x)
        for i in range(3):
            t=now()
            parts=[(a.copy(),b.copy(),st) for a,b,st in e.scan(x[:len(starts)],starts,set(starts))]
            dt=now()-t
            rec['times'].append(dt)
            hits=np.concatenate([a for a,b,c in parts])
            flags=np.concatenate([b for a,b,c in parts])
            assert np.array_equal(hits['chi']>3,flags)
            q=measure(hits,ref,True,64)
            print(name,i,'s',round(dt,5),'hits',len(hits),'missing',len(q['missing']),'extra',len(q['extra']),
                  'error',q['fields']['snr']['max_abs'],flush=True)
            if q['missing'] or q['extra']:
                print(q['missing'][:2],q['extra'][:2],flush=True)
            ok(q)
        e.close()
        rec.update(check=q,median=statistics.median(rec['times']),
                   totals={k:sum(z[k] for _,_,z in parts) for k in ('jobs','dense','admitted','ties','plateaus')})
        rec['samples'].append(monitor())
        save(V/'tests/profile.json',results)
    for mode in (3,1,2,0):profile(200,mode,2)
    mode=min(range(4),key=lambda m:results[f'b200-m{m}-s2-l64']['median'])
    for b in (8,40,1000):profile(b,mode,2)
    b=min((8,40,200,1000),key=lambda b:results[f'b{b}-m{mode}-s2-l64']['median'])
    profile(b,mode,1)
    profile(b,mode,2,16)
    print('medians',{k:round(v['median'],5) for k,v in results.items()})
