"""Check all catalog controls and review-threshold candidates with real PyCBC FP64."""
import csv,math,sys,os
from pathlib import Path
import numpy as np
import scipy.signal
from selection import M,W,DETS,read,save
from search import inputs,STARTS,NOISE,V,sha,ref,a
from review import stream,SECS
from engines import SCALE,LO,HI,DF,N,prepare_x,prepare_bank,weights,pycbc_cpu
from numeric import series,Stats
from compare import make_bands,triggers
from phase2 import rows
from phase2_compare import measure
from check5 import ok
from admission import wait_for_memory
from hybrid6 import Hybrid

def frame_of(tick):
    return ((tick//1024-8)//16)*16
def site(d,x,times,out):
    spectra,p=a.prepare(x,STARTS,NOISE)
    data=prepare_x(np.stack([spectra[t] for t in STARTS]),p,64)
    norm=weights(bank,p)
    h=prepare_bank(bank,norm,64)
    assert [sha(v) for v in (p,h,data)]==read(out/(d+'.json'))['sha256']
    bands=[make_bands(v,p) for v in bank]
    psd=series(p*SCALE**2,64,1,True)
    e=Hybrid(h,bands,**read(V/'config.json'),audit=True)
    timed=stream(out,d)
    groups,frames={},{}
    for t in sorted(times):
        assert t in STARTS
        sx=series(spectra[t]*SCALE,64)
        e.submit(0,data[STARTS.index(t)],t,True,True)
        hits,bad,st=e.finish(0)
        target=timed[(timed['t']>=(t+8)*1024)&(timed['t']<(t+24)*1024)]
        assert np.array_equal(hits,target) and np.array_equal(bad,hits['chi']>3)
        assert not any(st[k] for k in ('nonfinite','lost','local_lost','errors64'))
        z32,roc,jobs,values=e.snapshot(0,st['jobs'])
        idx=np.argsort(jobs[:,0],kind='stable')
        jobs,values=jobs[idx],values[idx]
        edges=np.searchsorted(jobs[:,0],np.arange(1001))
        group,refnorm=[],[]
        for k,row in enumerate(bank):
            z,q,c=matched_filter_core(series(row*SCALE,64),sx,psd=psd,low_frequency_cutoff=30,
                                       high_frequency_cutoff=HI*DF)
            assert z.delta_t==1/1024 and q.delta_f==DF and not q.data[:LO].any() and not q.data[HI:].any()
            zref=z.data*c
            refnorm.append(4*DF/c)
            where=[out.name,d,t,k]
            stats.add('screen32',z32[k],zref,32,where)
            stats.add('reference_rocfft64',roc[k],zref,64,where)
            sl=slice(edges[k],edges[k+1])
            ticks=jobs[sl,1]
            if len(ticks):stats.add('sparse64',values['z'][sl],zref[ticks],64,where)
            group.append(triggers(zref,q.data[LO:HI]*c,bands[k],t))
        del z32,roc,jobs,values
        stats.add('norm',norm,np.asarray(refnorm),64,[out.name,d,t],True)
        expected=rows(group,-1)
        cmp=measure(target,expected,True,64)
        frames[str(t)]=dict(screen=st,peaks=cmp)
        ok(cmp)
        groups[t]=group
        print('PyCBC frame',out.name,d,t,st['jobs'],'refinements,',len(target),'peaks',flush=True)
    e.close()
    return groups,frames

def validate(i,records):
    out=W/'runs'/f'{i:02d}'
    x,proof=inputs(i)
    assert proof==read(out/'inputs.json')
    times={frame_of(v[key]) for v in records for key in ('h','l')}
    catalog=[e for e in read(M/'catalog.json')['events'].values() if proof['start_gps']<=e['GPS']<proof['end_gps']]
    if catalog:times.add(1792)
    check=dict(id=i,catalog=[e['commonName'] for e in catalog],comparisons=[])
    sites={}
    for d in DETS:sites[d],check[d]=site(d,x[d],times,out)
    both=[[[p for t in sorted(times) for p in sites[d][t][k]] for k in range(1000)] for d in DETS]
    pairs=a.pairs(*both)[0]
    review=[]
    for mode in ('raw','veto'):
        local=a.cluster(pairs,veto=mode=='veto')
        p=stream(out,mode)
        bg=np.sort(p['rank'][p['s']!=0])
        for r in records:
            if r['mode']!=mode:continue
            v,=[q for q in local if (q.k,q.h.t,q.l.t)==(r['k'],r['h'],r['l'])]
            score=v.rank if mode=='veto' else v.raw
            tail,far=a.far(bg,score,SECS)
            assert (tail,far)==(r['tail'],r['far_day'])
            assert abs(score-r['rank'])<=2e-10+2e-11*abs(score)
            review.append(dict(id=i,mode=mode,k=r['k'],h=r['h'],l=r['l'],control=r['control'],
                   network_snr=v.raw,H1_chi2r=v.h.chi,L1_chi2r=v.l.chi,rank=score,tail=tail,far_day=far,
                   max_chi2r_delta=max(abs(v.h.chi-r['H1_chi2r']),abs(v.l.chi-r['L1_chi2r'])),
                   max_snr_delta=max(abs(v.h.snr-r['H1_snr']),abs(v.l.snr-r['L1_snr']))))
        if catalog:
            from review import in_window
            got=[(q.k,q.h.t,q.l.t) for q in local if in_window(catalog[0]['GPS'],proof['read_gps'],q.h.t,q.l.t)]
            wanted=[(q['k'],q['h'],q['l']) for q in records if q['control'] and q['mode']==mode]
            assert got==wanted
    check['comparisons']=review
    return check
if __name__=='__main__':
    assert __debug__
    wait_for_memory(3900)
    pycbc_cpu()
    import pycbc
    from pycbc.filter.matchedfilter import matched_filter_core,get_cutoff_indices
    assert get_cutoff_indices(30,HI*DF,DF,N)==(LO,HI)
    bank=np.load('hour/bank.npy',mmap_mode='r')
    review=read(W/'review.json')
    which={r['id'] for r in review}
    which.update(h['id'] for h in read(M/'hours.json') if any(h['start_gps']<=e['GPS']<h['end_gps']
                   for e in read(M/'catalog.json')['events'].values()))
    stats=Stats()
    result=dict(version=pycbc.__version__,background='same-hour v2 slides for frame checks',hours=[])
    for i in sorted(which):
        wait_for_memory(3900)
        result['hours'].append(validate(i,[r for r in review if r['id']==i]))
        stats.save(W/'pycbc-errors.json')
        save(W/'pycbc-frames.json',result)
    assert len(review)==sum(len(r['comparisons']) for r in result['hours'])
    assert all(not s['nonfinite'] and (not s['bad'] or k=='screen32') for k,s in stats.data.items())
    print(pycbc.__version__,len(which),'hours with review frames,',len(review),'records checked',flush=True)
