"""Pointwise, not averaged, tolerances from PLAN.md. Never mask failed samples."""
import json
from pathlib import Path
import numpy as np
from engines import LO,HI,N,M,DF,SCALE,dtype,engine,prepare_bank,prepare_x,weights,pycbc_cpu
def bounds(bits,chi=False):
    if chi:
        return (1e-8,1e-9) if bits==64 else (5e-4,1e-4)
    return (2e-10,2e-11) if bits==64 else (5e-5,1e-5)

class Stats:
    def __init__(self):
        self.data={}
    def add(self,label,actual,ref,bits,where,relative=False):
        atol,rtol=bounds(bits)
        if relative:
            atol=0.
        rec=self.data.setdefault(label,dict(n=0,bad=0,nonfinite=0,max_abs=0.,sum2=0.,worst_ratio=0.))
        delta=np.abs(actual-ref)
        finite=np.isfinite(delta)
        rec['nonfinite']+=int(delta.size-finite.sum())
        limit=atol+rtol*np.abs(ref)
        rec['n']+=delta.size
        rec['bad']+=int(np.count_nonzero((delta>limit)|~finite))
        if not finite.all():
            delta=np.where(finite,delta,0.)
            limit=np.where(finite,limit,1.)
        rec['sum2']+=float(np.sum(np.square(delta,dtype=np.float64),dtype=np.float64))
        peak=float(delta.max())
        if peak>rec['max_abs']:
            rec.update(max_abs=peak,max_at=[where,*map(int,np.unravel_index(int(delta.argmax()),delta.shape))])
        rec['worst_ratio']=max(rec['worst_ratio'],float(np.max(delta/limit)))
        if relative: rec['max_relative']=rec['worst_ratio']*rtol
    def save(self,path):
        rows={}
        for k,v in self.data.items():
            r=v.copy()
            r['rms']=(r.pop('sum2')/r['n'])**.5
            rows[k]=r
        Path(path).write_text(json.dumps(rows,indent=2)+'\n')

def series(x,bits,fill=0,real=False):
    from pycbc.types import FrequencySeries
    dt=(np.float32 if bits==32 else np.float64) if real else dtype(bits)
    a=np.full(N//2+1,fill,dtype=dt)
    a[LO:HI]=x
    return FrequencySeries(a,delta_f=DF,copy=False)

def direct(h,x,psd,bits,guard=False):
    # A separate PyCBC call uses physical frequencies, its own norm and PSD division.
    from pycbc.filter.matchedfilter import matched_filter_core
    h=series(h*SCALE,bits,fill=3 if guard else 0)
    x=series(x*SCALE,bits,fill=7 if guard else 0)
    p=series(psd*SCALE**2,bits,1,True)
    z,q,c=matched_filter_core(h,x,psd=p,low_frequency_cutoff=30,high_frequency_cutoff=HI*DF)
    assert z.delta_t==1/1024 and q.delta_f==DF
    assert not q.data[:LO].any() and not q.data[HI:].any()
    return z.data*c,4*DF/c

def norm_check(bank,psd,norm,stats,where):
    from pycbc.filter.matchedfilter import sigmasq
    for bits in (64,32):
        p=series(psd*SCALE**2,bits,1,True)
        ref=np.array([sigmasq(series(h*SCALE,bits),p,30,HI*DF)**.5 for h in bank])
        stats.add('norm_vs_sigmasq'+str(bits),norm,ref,bits,where,True)

def edges():
    pycbc_cpu()
    from pycbc.filter.matchedfilter import get_cutoff_indices
    assert get_cutoff_indices(30,HI*DF,DF,N)==(LO,HI)
    stats=Stats()
    p=np.ones(M)*1e-44
    h=np.zeros((2,M),complex)
    h[0,0]=h[1,-1]=1e-22
    x=np.full(M,1e-22*(1+2j))
    n=weights(h,p)
    for bits in (32,64):
        for kind in ('cpp','pycbc'):
            e=engine(kind,prepare_bank(h,n,bits),2)
            for sign in (1,-1):
                e.x[:]=prepare_x(x*sign,p,bits)
                z=e.execute(0)
                assert np.count_nonzero(e.q)==2
                assert e.q[0,LO]!=0 and e.q[1,HI-1]!=0
                for j,k in enumerate((LO,HI-1)):
                    phase=np.exp(2j*np.pi*((k*np.arange(N))%N)/N)
                    expected=sign*(1+2j)*(4*DF)**.5*phase
                    ref,norm=direct(h[j],x*sign,p,bits,True)
                    stats.add(f'{kind}{bits}_edge',z[j],expected,bits,[sign,k])
                    stats.add(f'direct{bits}_edge',ref,expected,bits,[sign,k])
    stats.save('edge_check.json')
    print(stats.data)
if __name__=='__main__':edges()
