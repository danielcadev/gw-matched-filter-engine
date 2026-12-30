"""Compare complete searches to the sealed reference and each paired run."""
import hashlib,math,os
from pathlib import Path
from decimal import Decimal
import numpy as np
import scipy.signal
from hour55 import a,mask,GPS
from test_pairs import csvrows,compare
from phase2_compare import measure
from differences import table
from check5 import array,ok
from summary import load,save
from admission import wait_for_memory
from bench6 import order,V

def case(label,r,kind):
    return V/'runs'/f'{label}-{r}-{kind}'
def reference(label):
    return Path('phase5/runs/1000-1-device' if label=='150914' else 'phase5_5/gpu')
def stream(folder,d):
    return array(folder/(d+'.bin'),d)
def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
def hashes(folder,d):
    s=load(folder/(d+'.json'))
    return ([s['psd_sha256']] if 'psd_sha256' in s else [])+s['sha256']
def masks(label):
    if label=='150914':full=noise=load('hour/metadata.json')['blind']
    else:
        full=list(range(0,3600,16))
        noise=[t for t in full if t+32<=2856 or t>=2904]
    return mask(full),mask(noise)

def event(out):
    # Only post-search checks see the catalog time or the reference winner.
    gps=Decimal(str(load('phase5_5/GW190412.json')['events']['GW190412_053044-v4']['GPS']))
    expected=load('phase5_5/result.json')['gpu']
    rec={}
    for m in ('veto','raw'):
        rows=csvrows(out,m)
        found=[(pos,r) for pos,r in enumerate(rows,1) if all(
               abs(Decimal(GPS)+Decimal(r[t])/1024-gps)<=Decimal('0.10') for t in ('h','l'))]
        (pos,r),=found
        witness=expected[m]['event']
        assert pos==witness['position'] and int(r['k'])==witness['k']
        assert float(r['far_day'])==witness['far_day'] and int(r['tail'])==witness['tail']
        rec[m]=dict(position=pos,total=len(rows),rank=float(r['rank']),tail=int(r['tail']),far_day=float(r['far_day']))
    assert rec['veto']['position']==1 and rec['veto']['far_day']<=1
    rec['k']=int(r['k'])
    for d,key in (('H1','h'),('L1','l')):
        t=int(r[key])
        assert t==witness[d]['tick']
        z=stream(out,d)
        item,=z[(z['k']==rec['k'])&(z['t']==t)]
        time=Decimal(GPS)+Decimal(t)/1024
        rec[d]=dict(tick=t,gps=str(time),offset_ms=float((time-gps)*1000),
                    snr=float(item['snr']),chi=float(item['chi']),rw=float(item['rw']))
        assert rec[d]['chi']<=3.
    rec['network']=math.hypot(rec['H1']['snr'],rec['L1']['snr'])
    rec['lag_ms']=1000*(rec['H1']['tick']-rec['L1']['tick'])/1024
    assert rec['network']>=8 and abs(rec['lag_ms'])<=12.
    return rec

def check_pairs(folder,full,noise,indices):
    slides=table(folder/'slides.csv')
    assert [int(s['shift_s']) for s in slides]==list(range(-200,201))
    for s in slides:
        shift=int(s['shift_s'])
        assert int(s['seconds'])==(a.exposure(noise,shift) if shift else full.sum())
    exposure=sum(int(s['seconds']) for s in slides if int(s['shift_s']))
    assert exposure==1342120
    result=dict(exposure=exposure,live=int(full.sum()))
    for mode in ('raw','veto'):
        p=stream(folder,mode)
        shifts=p['s'].astype('i4')
        assert np.all(np.diff(shifts)>=0)
        assert np.bincount(shifts+200,minlength=401).tolist()==[int(s[mode]) for s in slides]
        assert (np.abs(p['h']-p['l']-shifts*1024)<=12).all()
        scores=[]
        for d,field,sign in (('H1','h',-1),('L1','l',1)):
            z,keys,idx=indices[d]
            x=p['k'].astype('i8')*2**22+p[field]
            j=keys.searchsorted(x)
            assert np.array_equal(keys[j],x)
            hits=z[idx[j]]
            if mode=='veto':assert (hits['chi']<=3).all()
            scores.append(hits['rw' if mode=='veto' else 'snr'])
            sec=hits['t']//1024
            assert ((shifts==0)|(noise[sec]&noise[sec+sign*shifts])).all()
        rank=np.fromiter(map(math.hypot,*scores),float,count=len(p))
        error=abs(rank-p['rank'])
        assert np.all(error<=2e-10+2e-11*rank)
        fg=p[shifts==0]
        bg=np.sort(p['rank'][shifts!=0])
        rows=csvrows(folder,mode)
        assert len(fg)==len(rows) and (np.diff(fg['rank'])<=0).all()
        for row,(_,k,h,l,s) in zip(rows,fg):
            assert (int(row['k']),int(row['h']),int(row['l']),float(row['rank']))==(k,h,l,s)
            tail=len(bg)-int(np.searchsorted(bg,s,'left'))
            assert int(row['tail'])==tail and float(row['far_day'])==(1+tail)*86400/exposure
        sig=np.column_stack([p[f] for f in ('s','k','h','l')]).astype('<i4')
        tailfar=np.array([(int(r['tail']),float(r['far_day'])) for r in rows],dtype=[('tail','<i8'),('far_day','<f8')])
        result[mode]=dict(rows=len(p),foreground=len(fg),background=len(bg),passing=sum(float(r['far_day'])<=1 for r in rows),
            identity_sha256=digest(sig),tails_far_sha256=digest(tailfar),rank_hypot_mismatch=int((rank!=p['rank']).sum()),
            max_rank_hypot_error=float(error.max()))
    return result

def validate(label,r,kind):
    out=case(label,r,kind)
    tm=load(out/'time.json')
    assert (tm['label'],tm['rep'],tm['kind'],tm['rc'],tm['filters'])==(label,r,kind,0,450000)
    full,noise=masks(label)
    if kind=='v2':
        assert np.array_equal(np.fromfile(out/'mask.bin',dtype=bool).reshape(2,-1),np.stack([full,noise]))
        s=load(out/'stages.json')['native']
        assert s['threads']==2 and s['slide_s']==1342120 and s['live_s']==full.sum()
        if label=='150914':assert s['candidates']==load(reference(label)/'result.json')['candidates']
    indices={}
    rec={}
    for d in a.DETS:
        w=load(out/(d+'.json'))
        assert hashes(out,d)==hashes(reference(label),d)
        z=stream(out,d)
        assert (z['trial']==-1).all() and (z['k']>=0).all() and (z['k']<1000).all()
        assert (z['snr']>=4).all() and full[z['t']//1024].all()
        flags=z['chi']>3
        if (out/(d+'.reject')).exists():assert np.array_equal(flags,np.fromfile(out/(d+'.reject'),dtype='u1'))
        else:assert label=='150914' and kind=='cpu'
        if kind=='v2':
            assert w['frames']==225 and w['selected_frames']==full.sum()//16 and w['n']==len(z)
            assert w['config']==load(V/'config.json') and w['cpu']=={'H1':5,'L1':6}[d] and w['bad']==0
            diagnostic=load(V/'tests'/'final'/label/'summary.json')[d]
            for k in ('n','jobs','dense','admitted','active','d2h','ties','plateaus'):assert w[k]==diagnostic[k]
            assert np.array_equal(z,stream(V/'tests'/'final'/label,d))
        keys=z['k'].astype('i8')*2**22+z['t']
        idx=keys.argsort()
        keys=keys[idx]
        assert (np.diff(keys)>0).all()
        indices[d]=z,keys,idx
        rec[d]=dict(peaks=len(z),rejected=int(flags.sum()),inputs=hashes(out,d),
                    identity_veto_sha256=digest(np.column_stack([z['k'],z['t'],flags]).astype('<i4')))
    rec['pairs']=check_pairs(out,full,noise,indices)
    if label=='190412':rec['event']=event(out)
    against={'sealed':reference(label)}
    if kind=='v2':against.update({k:case(label,r,k) for k in ('cpu','gpu')})
    for name,ref in against.items():
        result=rec[name]=compare(out,ref)
        for d in a.DETS:
            q=measure(indices[d][0],stream(ref,d),True,64)
            ok(q)
            result[d]=q
    print(out.name,'verified',sum(rec[d]['peaks'] for d in a.DETS),'peaks',
          sum(rec['pairs'][m]['foreground'] for m in ('raw','veto')),'exact FARs',flush=True)
    return rec
if __name__=='__main__':
    assert __debug__
    wait_for_memory(2500)
    checks={}
    for label,r,kind in order():
        checks[f'{label}-{r}-{kind}']=validate(label,r,kind)
        save(V/'checks.json',checks)
    for label in ('150914','190412'):
        subset=[v for k,v in checks.items() if k.startswith(label)]
        assert len(subset)==9
        for d in a.DETS:assert all(v[d]==subset[0][d] for v in subset)
        for m in ('raw','veto'):
            for key in ('identity_sha256','tails_far_sha256'):
                assert len({v['pairs'][m][key] for v in subset})==1
    print('All exact identity, veto, order, tail and FAR checks passed.',flush=True)
