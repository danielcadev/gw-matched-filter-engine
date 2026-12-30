"""Exhaustive lag-level diagnostic. Never called by the timed production worker."""
import os,sys,hashlib
from pathlib import Path
import numpy as np
import scipy.signal
from hour55 import inputs,mask,a
from engines import N,prepare_bank,prepare_x,weights
from compare import make_bands
from phase2_compare import measure
from check5 import array,ok
from summary import load,save
from test_pairs import native,compare
from hybrid6 import Hybrid
from admission import wait_for_memory
from timing import monitor
V=Path('phase6_v2')
def run(label,path):
    wait_for_memory(3300)
    out=path/label
    out.mkdir(parents=True)
    a.check_lock()
    rec={'samples':[monitor()]}
    bank=np.load('hour/bank.npy',mmap_mode='r')
    if label=='150914':
        m=load('hour/metadata.json')
        starts,full,noise=m['valid'],m['blind'],m['blind']
        ref=Path('phase5/runs/1000-1-device')
    else:
        x,starts,noise,info=inputs()
        assert info==load('phase5_5/data.json')
        full=starts
        ref=Path('phase5_5/gpu')
    for d in a.DETS:
        if label=='150914':
            psd=np.load(f'hour/{d}_psd.npy')
            spec=np.load(f'hour/{d}_frames.npy',mmap_mode='r')
        else:
            sp,psd=a.prepare(x[d],starts,noise)
            spec=np.stack([sp[t] for t in starts])
            del sp
        data=prepare_x(spec,psd,64)
        h=prepare_bank(bank,weights(bank,psd),64)
        bands=[make_bands(v,psd) for v in bank]
        hashes=[hashlib.sha256(v).hexdigest() for v in (psd,h,data)]
        meta=load(ref/(d+'.json'))
        assert hashes==([meta['psd_sha256']]+meta['sha256'] if label=='150914' else meta['sha256'])
        device=Hybrid(h,bands,**load(V/'config.json'),audit=True)
        logs=[]
        with (out/(d+'.bin')).open('wb') as f,(out/(d+'.reject')).open('wb') as flags:
            for j,(hits,reject,s) in enumerate(device.scan(data,starts,set(full))):
                assert np.array_equal(hits['chi']>3,reject)
                hits.tofile(f)
                reject.tofile(flags)
                logs.append(dict(frame=starts[j],**s))
                if (j+1)%45==0:
                    rec['samples'].append(monitor())
                    print(label,d,j+1,'frames, above',sum(z['above'] for z in logs),
                          'max',max(z['worst32'] for z in logs),'bad32',sum(z['errors32'] for z in logs),flush=True)
        device.close()
        save(out/(d+'_frames.json'),logs)
        assert len(logs)==225
        q=rec[d]={k:(max if k.startswith('worst') else sum)(z[k] for z in logs) for k in s}
        q['sha256']=hashes
        q['lags_recomputed64']=q['dense']*N
        q['errors32_in_fully_recomputed_frames']=sum(z['errors32'] for z in logs if z['dense']==1000)
        q['errors32_outside_fully_recomputed_frames']=q['errors32']-q['errors32_in_fully_recomputed_frames']
        q['lags']=len(starts)*1000*N
        print(label,d,q,flush=True)
        singles=measure(array(out/(d+'.bin'),d),array(ref/(d+'.bin'),d),True,64)
        q['singles']=singles
        save(out/'summary.json',rec)
        ok(singles)
        assert q['errors32_outside_fully_recomputed_frames']==0 and q['worst32']<0.00999 and not any(q[k] for k in ('lost','local_lost','errors64','bad','nonfinite'))
        del h,data,bands,device
    np.stack([mask(full),mask(noise)]).tofile(out/'mask.bin')
    rec['native']=native(out,out,2)
    rec['pairs']=compare(out,ref)
    save(out/'summary.json',rec)
    print(label,'checked',flush=True)
if __name__=='__main__':
    for label in sys.argv[2:] or ('150914','190412'):run(label,V/'tests'/sys.argv[1])
