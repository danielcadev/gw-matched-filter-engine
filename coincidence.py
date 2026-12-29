"""Apply the locked pair, slide, clustering and injection rules to a long stream."""
from pathlib import Path
import sys,math,json,csv
import numpy as np
from phase2 import a,D,SINGLE,NAMES
from replay_check import wilson

PAIR=np.dtype([('s','i2'),('k','i2'),('h','i4'),('l','i4'),('rank','f8')])
def candidates(h,l,live):
    """Indices for all admissible integer shifts. Stable (template,H tick,L tick) order."""
    hi=np.searchsorted(h['k'],np.arange(1001))
    li=np.searchsorted(l['k'],np.arange(1001))
    blocks=[]
    for k in range(1000):
        lo=li[k]
        xt=l['t'][lo:li[k+1]]
        if not len(xt): continue
        for i in range(hi[k],hi[k+1],256):
            yt=h['t'][i:min(i+256,hi[k+1])]
            diff=np.subtract.outer(yt,xt)
            s=(diff+512)//1024
            y,x=np.where((abs(diff-s*1024)<=12)&(abs(s)<=200))
            shift=s[y,x]
            # Require both members in the intersection, no wrapping.
            u=yt[y]//1024-shift
            v=xt[x]//1024+shift
            ok=(u>=0)&(v>=0)&(u<len(live))&(v<len(live))
            take=np.flatnonzero(ok)
            take=take[live[u[take]] & live[v[take]]]
            if len(take):blocks.append(np.stack([shift[take],y[take]+i,x[take]+lo],axis=1).astype('i4'))
    if not blocks: return np.empty((0,3),dtype='i4')
    rows=np.concatenate(blocks)
    del blocks
    return rows[rows[:,0].argsort(kind='stable')]

def cluster(h,l,idx,s,veto):
    i,j=idx[:,1],idx[:,2]
    if veto:
        ok=(h['chi'][i]<=3)&(l['chi'][j]<=3)
        i,j=i[ok],j[ok]
    col='rw' if veto else 'snr'
    # Use the same math.hypot and stable tie break as the 15-template audit.
    scores=np.fromiter(map(math.hypot,h[col][i],l[col][j]),float,count=len(i))
    times=h['t'][i]
    taken=np.zeros(4096*1024+257,dtype=bool)
    keep=[]
    for n in np.argsort(-scores,kind='stable'):
        t=int(times[n])
        if not taken[t]:
            keep.append(n)
            taken[max(0,t-256):t+257]=True
    out=np.empty(len(keep),dtype=PAIR)
    out['s']=s
    out['k']=h['k'][i[keep]]
    out['h']=times[keep]
    out['l']=l['t'][j[keep]]
    out['rank']=scores[keep]
    return out

def stream(name,d):
    return np.memmap(D/f'{name}_{d}.bin',mode='r',dtype=SINGLE)

def trials_for(name,trials,background,seconds):
    dets=[stream(name,d) for d in a.DETS]
    out=[]
    for trial in trials:
        singles=[]
        for r in dets:
            groups=[[] for _ in range(1000)]
            lo,hi=np.searchsorted(r['trial'],[trial['id'],trial['id']+1])
            for _,k,t,rho,chi,rw in r[lo:hi]:
                groups[k].append(a.Trigger(int(t),float(rho),float(chi),float(rw)))
            singles.append(groups)
        pairs=a.pairs(*singles)[0]
        h=trial['t']*a.RATE+trial['h']
        l=trial['t']*a.RATE+trial['l']
        for mode in ('raw','veto'):
            hits=a.cluster(pairs,veto=mode=='veto')
            match=next((p for p in hits if max(abs(h-p.h.t),abs(l-p.l.t))<=.05*a.RATE),None)
            rank=(match.raw if mode=='raw' else match.rank) if match else 0.
            far=a.far(background[mode],rank,seconds)[1] if match else None
            out.append(dict(id=trial['id'],mode=mode,target=trial['target'],best=match.k if match else -1,
                   h=match.h.t if match else None,l=match.l.t if match else None,rank=rank,far_day=far,
                   passed=int(far is not None and far<=1)))
    return out

def write(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def summary(values):
    n=len(values)
    k=sum(r['best']>=0 for r in values)
    m=sum(r['passed'] for r in values)
    return dict(n=n,matched=k,passed=m,match_wilson=wilson(k,n),pass_wilson=wilson(m,n))
def analyze(name):
    meta=json.loads(Path('hour/metadata.json').read_text())
    live=np.zeros(4096,dtype=bool)
    for t in meta['blind']: live[t+8:t+24]=True
    assert live.sum()==meta['blind_s']
    h,l=[stream(name,d) for d in a.DETS]
    totals={}
    def blind(x,d):
        y=x[x['trial']==-1]
        assert live[y['t']//1024].all() and (y['snr']>=4).all()
        totals[d]={'singles':len(y),'rejected':int((y['chi']>3).sum())}
        return y[y['k'].argsort(kind='stable')]
    h,l=blind(h,'H1'),blind(l,'L1')
    print(name,totals,flush=True)
    cand=candidates(h,l,live)
    print('pairs before clustering',len(cand),flush=True)
    slides=[]
    modes=['raw','veto']
    files={m:(D/f'{name}_{m}.bin').open('wb') for m in modes}
    for s in a.SHIFTS:
        lo,hi=np.searchsorted(cand[:,0],[s,s+1])
        row=dict(shift_s=s,seconds=a.exposure(live,s))
        for m in modes:
            pairs=cluster(h,l,cand[lo:hi],s,m=='veto')
            row[m]=len(pairs)
            pairs.tofile(files[m])
        slides.append(row)
    for f in files.values():f.close()
    write(D/f'{name}_slides.csv',slides)
    del h,l,cand
    seconds=sum(r['seconds'] for r in slides if r['shift_s'])
    bg={}
    totals.update(slide_s=seconds,live_s=int(live.sum()),far_floor=86400/seconds)
    for m in modes:
        p=np.memmap(D/f'{name}_{m}.bin',dtype=PAIR,mode='r')
        bg[m]=np.sort(p['rank'][p['s']!=0])
        zero=p[p['s']==0]
        fg=[]
        for s,k,h,l,rank in zero:
            tail,far=a.far(bg[m],rank,seconds)
            fg.append(dict(k=k,h=h,l=l,lag_ms=(int(h)-int(l))*1000/1024,rank=rank,tail=tail,far_day=far))
        if fg:write(D/f'{name}_{m}_foreground.csv',fg)
        totals[m]=dict(background=len(bg[m]),foreground=len(fg),passing=sum(r['far_day']<=1 for r in fg),
                       min_far=fg[0]['far_day'] if fg else None,max_score=float(zero[0]['rank']) if fg else None)
    trials=json.loads(Path('hour/trials.json').read_text())
    rows=trials_for(name,trials,bg,seconds)
    write(D/f'{name}_trials.csv',rows)
    for m in modes:
        group=[r for r in rows if r['mode']==m]
        totals[m]['trials']=summary(group)
        totals[m]['by_target']={str(t):summary([r for r in group if r['target']==t]) for t in sorted(set(r['target'] for r in group))}
    (D/f'{name}_summary.json').write_text(json.dumps(totals,indent=2)+'\n')
    print(name,'slide_s',seconds,'veto',totals['veto']['trials'],flush=True)
if __name__=='__main__':
    for name in sys.argv[1:] or NAMES:analyze(name)
