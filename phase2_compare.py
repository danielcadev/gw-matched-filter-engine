"""Compare identities, continuous statistics, discrete cuts and FAR separately."""
import json
from pathlib import Path
import numpy as np
from coincidence import PAIR,SINGLE,stream,D,NAMES
from differences import table,diffs
from numeric import bounds

def ids(r,single):
    if single:
        return (((r['trial'].astype('i8')+1)*1024+r['k'])*2**22+r['t'])
    return ((((r['s'].astype('i8')+200)*1024+r['k'])*2**22+r['h'])*2**22+r['l'])

def measure(r,q,single,bits):
    key=ids(r,single)
    ref=ids(q,single)
    order=int(np.count_nonzero(key[:min(len(key),len(ref))]!=ref[:min(len(key),len(ref))]))
    out=dict(rows=len(r),reference=len(q),order_positions_different=order,missing=[],extra=[],fields={})
    if order==0 and len(key)==len(ref):
        left,right=r,q
    else:
        _,a,b=np.intersect1d(key,ref,return_indices=True)
        for tag,x,index in [('missing',q,b),('extra',r,a)]:
            mask=np.ones(len(x),dtype=bool)
            mask[index]=False
            out[tag]=x[mask].tolist()
        left,right=r[a],q[b]
    del key,ref
    for field in (('snr','chi','rw') if single else ('rank',)):
        atol,rtol=bounds(bits,field=='chi')
        diff=np.abs(left[field]-right[field])
        bad=(diff>atol+rtol*abs(right[field]))|~np.isfinite(diff)
        out['fields'][field]=dict(max_abs=float(diff.max(initial=0)),rms=float(np.mean(diff**2)**.5),
             bad=int(bad.sum()),examples=left[np.flatnonzero(bad)[:10]].tolist())
    if single:
        out['veto_changes']=int(np.count_nonzero((left['chi']>3)!=(right['chi']>3)))
    return out

def records(name,mode):
    return np.memmap(D/f'{name}_{mode}.bin',mode='r',dtype=PAIR)
def main():
    res={}
    for name,ref in [('cpp64','pycbc64'),('cpp32','pycbc32'),('cpp32','pycbc64'),('pycbc32','pycbc64')]:
        bits=int(name[-2:])
        tag=name+'_vs_'+ref
        result=res[tag]={}
        for d in ('H1','L1'):
            result[d]=measure(stream(name,d),stream(ref,d),True,bits)
        for mode in ('raw','veto'):
            result[mode]=measure(records(name,mode),records(ref,mode),False,bits)
        for tab,keys in [('trials','id mode'),('slides','shift_s'),('raw_foreground','k h l'),('veto_foreground','k h l')]:
            files=[D/f'{n}_{tab}.csv' for n in (name,ref)]
            result[tab]=diffs(*(table(p) if p.exists() else [] for p in files),keys.split(),bits)
        print(tag,flush=True)
        for k,v in result.items():
            print(k,'missing',len(v['missing']),'extra',len(v['extra']),'order',v.get('order_positions_different',v.get('order_diff')),
                  'errors',{f:len(e) for f,e in v.get('errors',{}).items()},
                  'tol',{f:r['bad'] for f,r in v.get('fields',{}).items()},flush=True)
        (D/'comparison.json').write_text(json.dumps(res,indent=2)+'\n')
if __name__=='__main__':main()
