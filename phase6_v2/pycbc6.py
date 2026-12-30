"""Independent GW190412 frame, all templates, both sites. No timing reuse."""
import math,os,hashlib
import numpy as np
import scipy.signal
from hour55 import inputs,D,CENTER,a,mask
from engines import prepare_bank,prepare_x,weights,engine,pycbc_cpu,SCALE,DF,N,LO,HI
from compare import triggers,make_bands
from phase2 import rows
from coincidence import PAIR,candidates,cluster
from phase2_compare import measure
from numeric import Stats,series
from check5 import ok
from check6 import V,case,stream,hashes,event
from summary import load,save
from hybrid6 import Hybrid
from admission import wait_for_memory

def window(r):
    return r[(r['t']>=(CENTER+8)*1024)&(r['t']<(CENTER+24)*1024)]
def check(d):
    spectra,psd=a.prepare(x[d],starts,noise)
    sx=series(spectra[CENTER]*SCALE,64)
    p=series(psd*SCALE**2,64,1,True)
    norm=weights(bank,psd)
    h=prepare_bank(bank,norm,64)
    data=prepare_x(np.stack([spectra[t] for t in starts]),psd,64)
    assert [hashlib.sha256(v).hexdigest() for v in (psd,h,data)]==hashes(run,d)
    bands=[make_bands(row,psd) for row in bank]
    e=Hybrid(h,bands,**load(V/'config.json'),audit=True)
    line=data[starts.index(CENTER)]
    e.submit(0,line,CENTER,True,True)
    hits,reject,st=e.finish(0)
    assert st['dense']==0 and not any(st[k] for k in ('errors32','errors64','lost','local_lost','nonfinite'))
    assert np.array_equal(hits,window(stream(run,d))) and np.array_equal(reject,hits['chi']>3)
    z32,roc64,jobs,values=e.snapshot(0,st['jobs'])
    e.close()
    # Job order may vary across launches. Re-index by physical template and tick.
    idx=np.argsort(jobs[:,0],kind='stable')
    jobs,values=jobs[idx],values[idx]
    offsets=np.searchsorted(jobs[:,0],np.arange(1001))
    cpp=engine('cpp',h,8)
    cpp.x[:]=line
    groups,refnorm=[],[]
    for first in range(0,1000,8):
        zcpu=cpp.execute(first//8)
        for j in range(8):
            k=first+j
            z,q,c=matched_filter_core(series(bank[k]*SCALE,64),sx,psd=p,
                                      low_frequency_cutoff=30,high_frequency_cutoff=HI*DF)
            assert z.delta_t==1/1024 and q.delta_f==DF and not q.data[:LO].any() and not q.data[HI:].any()
            ref=z.data*c
            refnorm.append(4*DF/c)
            stats.add('screen32_vs_pycbc64',z32[k],ref,32,[d,k])
            stats.add('reference_rocfft64_vs_pycbc64',roc64[k],ref,64,[d,k])
            stats.add('reference_fftw64_vs_pycbc64',zcpu[j],ref,64,[d,k])
            sl=slice(offsets[k],offsets[k+1])
            ticks=jobs[sl,1]
            if len(ticks):
                stats.add('sparse64_vs_pycbc64',values['z'][sl],ref[ticks],64,[d,k])
            groups.append(triggers(ref,q.data[LO:HI]*c,bands[k],CENTER))
    stats.add('norm',norm,np.asarray(refnorm),64,[d],True)
    reference=rows(groups,-1)
    details[d]=dict(selected=len(reference),refined=st['jobs'])
    for kind in ('v2','gpu','cpu'):
        timed=window(stream(case('190412',1,kind),d))
        q=measure(timed,reference,True,64)
        ok(q)
        details[d][kind]=q
        if kind=='v2':
            item=winner[d]
            j=(reference['k']==winner['k'])&(reference['t']==item['tick'])
            assert j.sum()==1
            details[d]['event']=dict(tick=item['tick'],k=winner['k'],pycbc_chi=float(reference['chi'][j][0]),
                pycbc_snr=float(reference['snr'][j][0]),abs_chi_diff=float(abs(reference['chi'][j][0]-item['chi'])),
                abs_snr_diff=float(abs(reference['snr'][j][0]-item['snr'])))
    print(d,details[d]['event'],flush=True)
    return groups

if __name__=='__main__':
    assert __debug__
    wait_for_memory(3600)
    pycbc_cpu()
    import pycbc
    from pycbc.filter.matchedfilter import matched_filter_core,get_cutoff_indices
    assert get_cutoff_indices(30,HI*DF,DF,N)==(LO,HI)
    run=case('190412',1,'v2')
    winner=event(run)
    x,starts,noise,info=inputs()
    assert info==load(D/'data.json')
    bank=np.load('hour/bank.npy',mmap_mode='r')
    details=dict(pycbc=pycbc.__version__,gps=info['frame_gps'],background='v2 run 1, all nonzero shifts')
    stats=Stats()
    by_site=[check(d) for d in a.DETS]
    stats.save(V/'tests/pycbc-lags.json')
    assert all(v['bad']==v['nonfinite']==0 for v in stats.data.values())
    assert stats.data['screen32_vs_pycbc64']['n']==2000*N
    assert stats.data['sparse64_vs_pycbc64']['n']==sum(details[d]['refined'] for d in a.DETS)
    local=a.pairs(*by_site)[0]
    h,l=[window(stream(run,d)) for d in a.DETS]
    c=candidates(h,l,mask(starts))
    for m in ('raw','veto'):
        wanted=a.cluster(local,veto=m=='veto')
        ref=np.array([(0,p.k,p.h.t,p.l.t,p.rank if m=='veto' else p.raw) for p in wanted],dtype=PAIR)
        pairs=cluster(h,l,c[c[:,0]==0],0,m=='veto')
        d=details[m]=measure(pairs,ref,False,64)
        ok(d)
        full=stream(run,m)
        bg=np.sort(full['rank'][full['s']!=0])
        tails=[a.far(bg,r,1342120) for r in ref['rank']]
        assert tails==[a.far(bg,r,1342120) for r in pairs['rank']]
        w=(ref['k']==winner['k'])&(ref['h']==winner['H1']['tick'])&(ref['l']==winner['L1']['tick'])
        i,=np.flatnonzero(w)
        assert tails[i]==(winner[m]['tail'],winner[m]['far_day'])
        d.update(all_tails_and_far_identical=True,event_far=tails[i][1],event_rank=float(ref['rank'][i]))
    save(V/'tests/pycbc-event.json',details)
    print('PyCBC',pycbc.__version__,'all frozen checks passed',flush=True)
