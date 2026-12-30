"""Replay one hour in a fresh process. The two reference searches use sealed code."""
from time import perf_counter as now
started=now()
import os,sys,csv,hashlib,multiprocessing as mp,resource
from pathlib import Path
import numpy as np
import scipy.signal
import hour55 as held
from compare import a,make_bands
from prepare import read
from engines import prepare_bank,prepare_x,weights
from hybrid6 import Hybrid
from test_pairs import native
from summary import load,save
V=Path('phase6_v2')
os.environ['OMP_NUM_THREADS']=os.environ['OPENBLAS_NUM_THREADS']='1'
def digest(x):
    return hashlib.sha256(x).hexdigest()
def hybrid_scan(d,core,kind,x,starts,noise,bank,out,full,config):
    assert kind=='v2'
    os.sched_setaffinity(0,{core})
    start=now()
    spec,psd=a.prepare(x,starts,noise)
    spectra=np.stack([spec[t] for t in starts])
    del spec
    cond=now()
    data=prepare_x(spectra,psd,64)
    del spectra
    h=prepare_bank(bank,weights(bank,psd),64)
    bands=[make_bands(v,psd) for v in bank]
    hashes=[digest(v) for v in (psd,h,data)]
    prep=now()
    e=Hybrid(h,bands,**config)
    ready=now()
    e.warm(data)
    warm=now()
    frames=[]
    written=0.
    with (out/(d+'.bin')).open('wb') as f,(out/(d+'.reject')).open('wb') as vf:
        for j,(hits,bad,st) in enumerate(e.scan(data,starts,set(full))):
            t=now()
            hits.tofile(f)
            bad.tofile(vf)
            written+=now()-t
            frames.append(st)
            if (j+1)%75==0:print('v2',d,j+1,'frames',flush=True)
    done=now()
    assert len(frames)==225 and os.sched_getaffinity(0)=={core}
    e.close()
    end=now()
    counts={k:sum(f[k] for f in frames) for k in ('n','ties','plateaus','jobs','dense','admitted','active','d2h','bad')}
    save(out/(d+'.json'),dict(sha256=hashes,cpu=core,config=config,frames=len(frames),selected_frames=len(full),
        device_bytes=e.device_bytes,pinned_bytes=e.pinned_bytes,peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        prep_s=ready-start,conditioning_s=cond-start,weight_bands_hash_s=prep-cond,plan_upload_s=ready-prep,
        warm_s=warm-ready,scan_s=done-warm,write_s=written,close_s=end-done,total_s=end-start,**counts))

def main(label,kind,out):
    assert __debug__ and os.sched_getaffinity(0)=={5,6}
    assert label in ('150914','190412') and kind in ('cpu','gpu','v2')
    assert label=='190412' or kind=='v2'
    assert out.resolve().is_relative_to(V.resolve())
    a.check_lock()
    before=now()
    if label=='150914':
        meta=load('hour/metadata.json')
        data={d:read(d) for d in a.DETS}
        assert all(data[d][2]['sha256']==meta['inputs'][d]['sha256'] for d in a.DETS)
        good=data['H1'][1]&data['L1'][1]
        starts=[t for t in range(240,3825,16) if good[t:t+32].all()]
        full=noise=[t for t in starts if t+32<=2024 or t>=2072]
        assert starts==meta['valid'] and noise==meta['blind']
        x={d:data[d][0] for d in a.DETS}
        del data
        read_end=now()
        bank=np.empty((1000,len(a.K)),complex)
        with open('hour/bank.csv') as f:
            for i,row in enumerate(csv.DictReader(f)):
                assert int(row['id'])==i
                bank[i]=a.waveform(*(float(row[q]) for q in ('m1','m2','spin')))
                assert digest(bank[i])==row['sha256_c128']
            assert i==999
    else:
        x,starts,noise,info=held.inputs()
        assert info==load(held.D/'data.json')
        full=starts
        read_end=now()
        bank=np.load('hour/bank.npy',mmap_mode='r')
    assert bank.shape==(1000,len(a.K)) and len(starts)==225 and len(noise)==220
    generated=now()
    ctx=mp.get_context('fork')
    worker=hybrid_scan if kind=='v2' else held.scan
    extra=(full,load(V/'config.json')) if kind=='v2' else ()
    procs=[ctx.Process(target=worker,args=(d,core,kind,x[d],starts,noise,bank,out,*extra))
           for d,core in zip(a.DETS,(5,6))]
    for p in procs:p.start()
    for p in procs:p.join()
    assert all(p.exitcode==0 for p in procs),[p.exitcode for p in procs]
    del x,bank
    workers_done=now()
    post={}
    if kind=='v2':
        np.stack([held.mask(full),held.mask(noise)]).tofile(out/'mask.bin')
        post=native(out,out,2)
        assert post['slide_s']==1342120 and post['live_s']==16*len(full)
    else:
        held.pairs(out,starts,noise)
    end=now()
    save(out/'stages.json',dict(label=label,kind=kind,k=1000,import_lock_s=before-started,
        read_mask_s=read_end-before,bank_s=generated-read_end,workers_wall_s=workers_done-generated,
        post_s=end-workers_done,data_to_far_s=end-before,native=post))
    print('FAR complete',label,kind,round(end-before,4),'s',flush=True)
if __name__=='__main__':main(sys.argv[1],sys.argv[2],Path(sys.argv[3]))
