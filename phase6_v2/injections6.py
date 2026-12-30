"""Replay the 84 frozen off-bank injections as a separate regression test."""
import numpy as np
import scipy.signal
from validate5 import groups,cluster_flags
from engines import N,DF,prepare_bank,prepare_x,weights
from compare import a,make_bands
from hybrid6 import Hybrid
from check6 import V,stream,case
from differences import diffs,table
from phase2_compare import measure
from check5 import ok
from summary import load,save,write
from admission import wait_for_memory

def site(d):
    psd=np.load(f'hour/{d}_psd.npy')
    bank=np.load('hour/bank.npy',mmap_mode='r')
    h=prepare_bank(bank,weights(bank,psd),64)
    frames=dict(zip(meta['valid'],np.load(f'hour/{d}_frames.npy',mmap_mode='r')))
    det_time,sign=('h',1) if d=='H1' else ('l',-1)
    data=[]
    for trial in trials:
        t=trial['t']
        assert t in meta['blind']
        wave=a.waveform(*trial['param'])
        norm=np.sqrt(4*DF*np.sum(abs(wave)**2/psd))
        scale=sign*trial['target']/(np.sqrt(2)*norm)
        pulse=wave*scale*np.exp(1j*trial['phase'])*a.ROOTS[(-trial[det_time]*a.K)%N]
        assert abs(np.sqrt(8*DF*np.sum(abs(pulse)**2/psd))-trial['target'])<1e-11
        data.append(prepare_x(frames[t]+pulse,psd,64))
    starts=[v['t'] for v in trials]
    e=Hybrid(h,[make_bands(v,psd) for v in bank],**load(V/'config.json'),audit=True)
    logs=[]
    with (out/(d+'.bin')).open('wb') as f,(out/(d+'.reject')).open('wb') as vf:
        for i,(hits,bad,st) in enumerate(e.scan(data,starts,set(starts))):
            assert np.array_equal(hits['chi']>3,bad) and trials[i]['id']==i
            copy=hits.copy()
            copy['trial']=i
            copy.tofile(f)
            bad.tofile(vf)
            logs.append(st)
    e.close()
    assert len(logs)==84
    sums={k:sum(s[k] for s in logs) for k in ('n','jobs','dense','near_lost','lost','local_lost','errors32','errors64','nonfinite')}
    sums.update({k:max(s[k] for s in logs) for k in ('worst32','worst64')})
    assert sums['worst32']<0.00999 and not any(sums[k] for k in ('lost','local_lost','errors32','errors64','nonfinite'))
    hits=stream(out,d)
    result=measure(hits,stream(ref,d),True,64)
    ok(result)
    flags=np.fromfile(out/(d+'.reject'),dtype='u1')
    assert np.array_equal(flags,np.fromfile(ref/(d+'.reject'),dtype='u1'))
    checks[d]=dict(screen=sums,values=result)
    print(d,sums,flush=True)
    return hits,flags

if __name__=='__main__':
    assert __debug__
    wait_for_memory(2900)
    a.check_lock()
    ref=V.parent/'phase5/large'
    out=V/'tests/injections'
    out.mkdir(exist_ok=True)
    meta=load('hour/metadata.json')
    trials=load('hour/trials.json')
    assert len(trials)==84
    checks={}
    sites=[site(d) for d in a.DETS]
    background={}
    for mode in ('raw','veto'):
        p=stream(case('150914',1,'v2'),mode)
        background[mode]=np.sort(p['rank'][p['s']!=0])
    rows=[]
    for t in trials:
        both=[]
        for hits,flags in sites:
            lo,hi=np.searchsorted(hits['trial'],[t['id'],t['id']+1])
            both.append(groups(hits[lo:hi],flags[lo:hi],1000))
        pairs=a.pairs(*both)[0]
        h,l=[t['t']*a.RATE+t[key] for key in ('h','l')]
        for mode in ('raw','veto'):
            chosen=cluster_flags(pairs,veto=mode=='veto')
            hit=next((p for p in chosen if max(abs(h-p.h.t),abs(l-p.l.t))<=.05*a.RATE),None)
            score=(hit.raw if mode=='raw' else hit.rank) if hit else 0.
            far=a.far(background[mode],score,1342120)[1] if hit else None
            rows.append(dict(id=t['id'],mode=mode,target=t['target'],best=hit.k if hit else -1,
                 h=hit.h.t if hit else None,l=hit.l.t if hit else None,rank=score,far_day=far,
                 passed=int(far is not None and far<=1)))
    write(out/'trials.csv',rows)
    for label,path in [('phase5',ref/'trials.csv'),('cpu',V.parent/'phase2/cpp64_trials.csv')]:
        res=checks[label]=diffs(table(out/'trials.csv'),table(path),['id','mode'],64)
        ok(res)
    checks['veto']={str(s):dict(total=len(rr),matched=sum(r['best']>=0 for r in rr),passed=sum(r['passed'] for r in rr))
                    for s in sorted({t['target'] for t in trials})
                    for rr in [[r for r in rows if r['target']==s and r['mode']=='veto']]}
    save(out/'checks.json',checks)
    print('84 injections, two modes, all decisions and FARs equal',checks['veto'],flush=True)
