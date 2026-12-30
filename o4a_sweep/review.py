"""Unblind only after all intervals finish. Verify every veto, pair, slide and FAR."""
from decimal import Decimal
from pathlib import Path
import csv,math
import numpy as np
import scipy.signal
from selection import W,M,DETS,read,save
from search import STARTS,NOISE,ref,a
from differences import table
from check5 import array
from summary import write
from admission import wait_for_memory
SECS=1342120
def stream(out,key):
    return array(out/(key+'.bin'),key)
def in_window(gps,b,h,l):
    return all(abs(Decimal(b)+Decimal(int(t))/1024-Decimal(str(gps)))<=Decimal('0.10') for t in (h,l))
def verify(i):
    out=W/'runs'/f'{i:02d}'
    proof=read(out/'inputs.json')
    assert proof['id']==i and proof['end_gps']-proof['start_gps']==3600
    b=proof['read_gps']
    data=read(out/'time.json')
    assert data['rc']==0 and data['filters']==450000
    dt=read(out/'stages.json')
    full,noise=ref.mask(STARTS),ref.mask(NOISE)
    assert np.array_equal(np.fromfile(out/'mask.bin',dtype='?').reshape(2,-1),np.stack([full,noise]))
    singles={}
    stats={}
    for d in DETS:
        r=stream(out,d)
        s=stats[d]=read(out/(d+'.json'))
        assert s['n']==len(r) and s['frames']==s['selected_frames']==225 and not s['bad']
        assert s['config']==read('phase6_v2/config.json') and s['cpu']=={'H1':5,'L1':6}[d]
        assert (r['trial']==-1).all() and (r['k']>=0).all() and (r['k']<1000).all()
        assert (r['snr']>=4).all() and (r['chi']>=0).all() and full[r['t']//1024].all()
        assert all(np.isfinite(r[field]).all() for field in ('snr','chi','rw'))
        assert np.array_equal(np.fromfile(out/(d+'.reject'),dtype='u1'),r['chi']>3)
        keys=r['k'].astype('i8')*2**22+r['t']
        idx=keys.argsort()
        keys=keys[idx]
        assert (np.diff(keys)>0).all()
        singles[d]=r,keys,idx
    slides=table(out/'slides.csv')
    assert [int(s['shift_s']) for s in slides]==list(range(-200,201))
    for s in slides:
        n=int(s['shift_s'])
        assert int(s['seconds'])==(a.exposure(noise,n) if n else 3600)
    assert sum(int(s['seconds']) for s in slides if int(s['shift_s']))==SECS
    catalog=[x for x in read(M/'catalog.json')['events'].values() if b+8<=x['GPS']<b+3608]
    assert len(catalog)<=1 and all(1808<=z['GPS']-b<1809 for z in catalog)
    event=catalog[0] if catalog else None
    row=dict(id=i,start_gps=b+8,end_gps=b+3608,control=event['commonName'] if event else '',
        wall_s=data['wall_s'],data_to_far_s=dt['data_to_far_s'],read_s=dt['read_s'],workers_s=dt['workers_s'],
        max_detector_scan_s=max(s['scan_s'] for s in stats.values()),post_s=dt['post_s'],
        H1_peaks=len(singles['H1'][0]),L1_peaks=len(singles['L1'][0]),dense_rows=sum(s['dense'] for s in stats.values()),
        rejected=sum(int((v[0]['chi']>3).sum()) for v in singles.values()),slides_s=SECS)
    selected=[]
    for mode in ('raw','veto'):
        pairs=stream(out,mode)
        offsets=pairs['s'].astype('i4')
        assert (np.diff(offsets)>=0).all()
        assert np.bincount(offsets+200,minlength=401).tolist()==[int(s[mode]) for s in slides]
        assert (abs(pairs['h']-pairs['l']-1024*offsets)<=12).all()
        scores,by_site=[],{}
        for d,field,sign in (('H1','h',-1),('L1','l',1)):
            r,keys,idx=singles[d]
            key=pairs['k'].astype('i8')*2**22+pairs[field]
            pos=keys.searchsorted(key)
            assert np.array_equal(keys[pos],key)
            hit=r[idx[pos]]
            sec=hit['t']//1024
            assert ((offsets==0)|(noise[sec]&noise[sec+sign*offsets])).all()
            if mode=='veto':assert (hit['chi']<=3).all()
            scores.append(hit['rw' if mode=='veto' else 'snr'])
            by_site[d]=hit[offsets==0]
        rank=np.fromiter(map(math.hypot,*scores),float,count=len(pairs))
        assert np.all(abs(rank-pairs['rank'])<=2e-10+2e-11*rank)
        fg=pairs[offsets==0]
        bg=np.sort(pairs['rank'][offsets!=0])
        tab=table(out/(mode+'.csv'))
        assert len(tab)==len(fg) and (np.diff(fg['rank'])<=0).all()
        row[mode+'_foreground']=len(fg)
        row[mode+'_background']=len(bg)
        row[mode+'_under_1d']=0
        row[mode+'_min_far_day']=float(tab[0]['far_day']) if tab else None
        matched=False
        for j,(p,q) in enumerate(zip(fg,tab)):
            _,k,h,l,score=p
            assert (int(q['k']),int(q['h']),int(q['l']),float(q['rank']))==(k,h,l,score)
            tail=len(bg)-int(np.searchsorted(bg,score,'left'))
            far=(1+tail)*86400/SECS
            assert (tail,far)==(int(q['tail']),float(q['far_day']))
            if far<1:row[mode+'_under_1d']+=1
            same=event and in_window(event['GPS'],b,h,l)
            x,y=by_site['H1'][j],by_site['L1'][j]
            passes=max(x['chi'],y['chi'])<=3
            if not (same or (far<1 and passes)):continue
            network=math.hypot(x['snr'],y['snr'])
            if same:
                assert not matched
                matched=True
            selected.append(dict(id=i,mode=mode,control=event['commonName'] if same else '',position=j+1,k=int(k),
                h=int(h),l=int(l),H1_gps=str(Decimal(b)+Decimal(int(h))/1024),L1_gps=str(Decimal(b)+Decimal(int(l))/1024),
                lag_ms=(int(h)-int(l))*1000/1024,H1_snr=float(x['snr']),L1_snr=float(y['snr']),
                H1_chi2r=float(x['chi']),L1_chi2r=float(y['chi']),network_snr=network,rank=float(score),
                tail=tail,far_day=far,passes_chi=int(passes),passes_far=int(far<1),
                recovered=int(bool(same) and mode=='veto' and passes and network>=8)))
        if event:row[mode+'_match']=int(matched)
        else:row[mode+'_match']=''
    return row,selected,proof,data['samples']
if __name__=='__main__':
    assert __debug__ and len(list((W/'runs').glob('[0-9][0-9]/time.json')))==24
    wait_for_memory(2300)
    hours,review,resources=[],[],[]
    prev=None
    for i in range(24):
        row,sel,proof,samples=verify(i)
        if prev:
            assert prev['end_gps']<=proof['start_gps']
            if prev['end_gps']==proof['start_gps']:
                for d in DETS:assert prev['detectors'][d]['tail16']==proof['detectors'][d]['head16']
        prev=proof
        hours.append(row);review.extend(sel);resources.extend(samples)
        print(i,row['control'],row['veto_under_1d'],row['veto_match'],flush=True)
    write(W/'hours.csv',hours)
    if review:write(W/'review.csv',review)
    save(W/'review.json',review)
    total={k:sum(r[k] for r in hours) for k in ('wall_s','data_to_far_s','read_s','workers_s','max_detector_scan_s',
        'post_s','H1_peaks','L1_peaks','dense_rows','rejected','raw_foreground','raw_background','veto_foreground',
        'veto_background','raw_under_1d','veto_under_1d','slides_s')}
    assert sum(r['end_gps']-r['start_gps'] for r in hours)==86400
    assert total['veto_under_1d']==sum(s['mode']=='veto' and s['passes_far'] for s in review)
    total.update(started=resources[0]['utc'],ended=resources[-1]['utc'],elapsed_s=resources[-1]['at']-resources[0]['at'],
        filters=24*450000,live_s=86400,real_time=86400/total['wall_s'],filter_rate=24*450000/total['wall_s'],
        min_hour_s=min(x['wall_s'] for x in hours),max_hour_s=max(x['wall_s'] for x in hours),
        matched=[s['control'] for s in review if s['recovered']],
        uncatalogued_under_1d=sum(s['mode']=='veto' and not s['control'] and s['passes_far'] for s in review),
        n_samples=len(resources),min_free_GiB=min(x['free_GiB'] for x in resources),
        min_memory_GiB=min(x['MemAvailable'] for x in resources)/2**20,load1=[f(x['load'][0] for x in resources) for f in (min,max)],
        max_vram_GiB=max(x['mem_info_vram_used'] for x in resources)/2**30,
        gpu_busy_percent=[f(x['gpu_busy_percent'] for x in resources) for f in (min,max)])
    save(W/'summary.json',total)
    print(total,flush=True)
