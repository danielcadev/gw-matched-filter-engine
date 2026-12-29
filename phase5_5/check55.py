"""FP64 comparison after closing both searches. PyCBC checks every lag in the event frame."""
from decimal import Decimal
import math
from hour55 import *
from check5 import array,ok
from phase2_compare import measure
from differences import table,diffs
from numeric import Stats,series
from engines import pycbc_cpu,SCALE,DF,N
from admission import wait_for_memory

assert __debug__
wait_for_memory(3000)
runs=('gpu','cpu')
modes=('raw','veto')
x,starts,noise,info=inputs()
assert info==load(D/'data.json')
cat=load(D/'GW190412.json')['events']['GW190412_053044-v4']
ref=Decimal(str(cat['GPS']))
bank_meta=table('hour/bank.csv')
checks={}
result={}
def stream(engine,key):
    return array(D/engine/(key+'.bin'),key)
def tab(engine,key):
    return table(D/engine/(key+'.csv'))
def near(h,l):
    return all(abs(Decimal(GPS)+Decimal(int(t))/1024-ref)<=Decimal('0.10') for t in (h,l))
def window(r):
    return r[(r['t']>=(CENTER+8)*1024)&(r['t']<(CENTER+24)*1024)]
def describe(k,h,l,rank,tail,far,position,streams):
    rec=dict(position=position,k=int(k),template=bank_meta[int(k)],rank=float(rank),
             lag_ms=(int(h)-int(l))*1000/1024,tail=int(tail),far_day=float(far))
    for d,t in zip(a.DETS,(h,l)):
        r=streams[d]
        [v]=r[(r['t']==int(t))&(r['k']==int(k))]
        gps=Decimal(GPS)+Decimal(int(t))/1024
        rec[d]=dict(tick=int(t),gps=str(gps),offset_ms=float((gps-ref)*1000),snr=float(v['snr']),
                    reduced_chi2=float(v['chi']),rw=float(v['rw']))
    rec['network']=math.hypot(*(rec[d]['snr'] for d in a.DETS))
    rec['recovered']=near(h,l) and abs(rec['lag_ms'])<=12 and rec['network']>=8 and all(rec[d]['reduced_chi2']<=3 for d in a.DETS)
    rec['passes_far']=float(far)<=1
    return rec

live=mask(starts)
blind=mask(noise)
assert live.sum()==3600 and blind.sum()==3520
seconds=sum(a.exposure(blind,s) for s in a.SHIFTS if s)
assert seconds==1342120
for d in a.DETS:
    assert load(D/'gpu'/(d+'.json'))['sha256']==load(D/'cpu'/(d+'.json'))['sha256']
    checks[d]=measure(*(stream(b,d) for b in runs),True,64)
checks['slides']=diffs(*(tab(b,'slides') for b in runs),['shift_s'],64)
for m in modes:
    checks[m]=measure(*(stream(b,m) for b in runs),False,64)
    checks[m+'_zero']=diffs(*(tab(b,m) for b in runs),['k','h','l'],64)

for b in runs:
    t=load(D/b/'time.json')
    samples=t['samples']
    rec=result[b]=dict(wall_s=t['wall_s'],filters_per_s=450000/t['wall_s'],
        min_disk_GiB=min(s['free_GiB'] for s in samples),
        min_mem_MiB=min(s['MemAvailable'] for s in samples)/1024,
        load1=[f(s['load'][0] for s in samples) for f in (min,max)],
        gpu_busy=[f(s['gpu_busy_percent'] for s in samples) for f in (min,max)])
    singles={d:stream(b,d) for d in a.DETS}
    indices={}
    for d,r in singles.items():
        flags=np.fromfile(D/b/(d+'.reject'),dtype='u1')
        assert np.array_equal(flags,r['chi']>3)
        assert (r['snr']>=4).all() and live[r['t']//1024].all()
        keys=r['k'].astype('i8')*2**22+r['t']
        idx=keys.argsort()
        keys=keys[idx]
        assert (np.diff(keys)>0).all()
        indices[d]=(keys,idx)
        rec[d]=dict(peaks=len(r),rejected=int(flags.sum()))
    slides=tab(b,'slides')
    assert [int(s['shift_s']) for s in slides]==list(a.SHIFTS)
    for row in slides:
        shift=int(row['shift_s'])
        assert int(row['seconds'])==(a.exposure(blind,shift) if shift else 3600)
    for m in modes:
        pairs=stream(b,m)
        shifts=pairs['s'].astype('i4')
        assert np.bincount(shifts+200,minlength=401).tolist()==[int(s[m]) for s in slides]
        assert (abs(pairs['h']-pairs['l']-1024*shifts)<=12).all()
        scores=[]
        for d,field,sign in [('H1','h',-1),('L1','l',1)]:
            keys,idx=indices[d]
            key=pairs['k'].astype('i8')*2**22+pairs[field]
            j=keys.searchsorted(key)
            assert np.array_equal(keys[j],key)
            hit=singles[d][idx[j]]
            if m=='veto':assert (hit['chi']<=3).all()
            scores.append(hit['rw' if m=='veto' else 'snr'])
            u=hit['t']//1024
            assert ((shifts==0)|(blind[u]&blind[u+sign*shifts])).all()
        assert np.array_equal(pairs['rank'],np.fromiter(map(math.hypot,*scores),float))
        fg=pairs[shifts==0]
        bg=pairs['rank'][shifts!=0]
        records=tab(b,m)
        assert len(records)==len(fg) and (np.diff(fg['rank'])<=0).all()
        winner=None
        for pos,(r,p) in enumerate(zip(records,fg),1):
            _,k,h,l,rank=p
            assert (int(r['k']),int(r['h']),int(r['l']),float(r['rank']))==(k,h,l,rank)
            tail=int(np.count_nonzero(bg>=rank))
            far=(1+tail)*86400/seconds
            assert int(r['tail'])==tail and float(r['far_day'])==far
            if winner is None and near(h,l):winner=describe(k,h,l,rank,tail,far,pos,singles)
        rec[m]=dict(background=len(bg),foreground=len(fg),passing=sum(float(r['far_day'])<=1 for r in records),
                    highest=float(fg[0]['rank']),event=winner)
    del indices,singles
result['ratio']=result['cpu']['wall_s']/result['gpu']['wall_s']
result['background_seconds']=seconds
save(D/'result.json',result)
save(D/'checks.json',checks)
print('Hour compared. Starting PyCBC.',flush=True)

pycbc_cpu()
import pycbc
from pycbc.filter.matchedfilter import matched_filter_core,get_cutoff_indices
assert get_cutoff_indices(30,HI*DF,DF,N)==(LO,HI)
stats=Stats()
bank=np.load('hour/bank.npy',mmap_mode='r')
groups=[]
py_hits={}
def reference(d):
    spectra,psd=a.prepare(x[d],starts,noise)
    sx=series(spectra[CENTER]*SCALE,64)
    p=series(psd*SCALE**2,64,1,True)
    data=prepare_x(spectra[CENTER],psd,64)
    norm=weights(bank,psd)
    h=prepare_bank(bank,norm,64)
    assert [hashlib.sha256(v).hexdigest() for v in (psd,h)]==load(D/'gpu'/(d+'.json'))['sha256'][:2]
    bands=[make_bands(v,psd) for v in bank]
    z_gpu=np.empty((len(bank),N),dtype=np.complex128)
    gpu=Device(h,8,bands)
    hits,flags=gpu.frame(data,CENTER,check=z_gpu)
    assert np.array_equal(hits,window(stream('gpu',d))) and np.array_equal(flags,hits['chi']>3)
    gpu.close()
    cpp=engine('cpp',h,8)
    cpp.x[:]=data
    norms=[]
    hits=[]
    for i in range(125):
        z_cpu=cpp.execute(i)
        for j in range(8):
            k=i*8+j
            z,q,c=matched_filter_core(series(bank[k]*SCALE,64),sx,psd=p,
                                     low_frequency_cutoff=30,high_frequency_cutoff=HI*DF)
            assert z.delta_t==1/1024 and q.delta_f==DF and not q.data[:LO].any() and not q.data[HI:].any()
            refz=z.data*c
            norms.append(4*DF/c)
            stats.add('gpu_vs_pycbc',z_gpu[k],refz,64,[d,k])
            stats.add('cpu_vs_pycbc',z_cpu[j],refz,64,[d,k])
            hits.append(triggers(refz,q.data[LO:HI]*c,bands[k],CENTER))
    stats.add('norm',norm,np.asarray(norms),64,[d],True)
    return hits

for d in a.DETS:
    group=reference(d)
    groups.append(group)
    py_hits[d]=rows(group,-1)
    for b in runs:checks[b+'_vs_pycbc_'+d]=measure(window(stream(b,d)),py_hits[d],True,64)
    print('PyCBC',d,'checked',flush=True)
stats.save(D/'pycbc.json')
result['pycbc']=dict(version=pycbc.__version__,background='from the two hour searches',frame=info['frame_gps'])
local=a.pairs(*groups)[0]
for m in modes:
    clustered=a.cluster(local,veto=m=='veto')
    records=np.array([(0,v.k,v.h.t,v.l.t,v.rank if m=='veto' else v.raw) for v in clustered],dtype=PAIR)
    winner=None
    for b in runs:
        h,l=[window(stream(b,d)) for d in a.DETS]
        cand=candidates(h,l,live)
        local_run=cluster(h,l,cand[cand[:,0]==0],0,m=='veto')
        checks[b+'_vs_pycbc_'+m]=measure(local_run,records,False,64)
        full=stream(b,m)
        bg=np.sort(full['rank'][full['s']!=0])
        for pos,(_,k,u,v,score) in enumerate(records,1):
            f=a.far(bg,score,seconds)
            assert f==a.far(bg,local_run[pos-1]['rank'],seconds)
            if near(u,v):
                candidate=describe(k,u,v,score,*f,pos,py_hits)
                if winner is not None:assert candidate==winner
                winner=candidate
        other=result[b][m]['event']
        assert (winner is None)==(other is None)
        if other:
            for key in ('k','tail','far_day','recovered','passes_far'):assert winner[key]==other[key]
            for d in a.DETS:assert winner[d]['tick']==other[d]['tick']
    result['pycbc'][m]=dict(foreground=len(records),event=winner)
save(D/'result.json',result)
save(D/'checks.json',checks)
for check in checks.values():ok(check)
for s in stats.data.values():assert not s['bad'] and not s['nonfinite']
print('All frozen checks passed.')

