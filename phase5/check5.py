"""Offline validation of all timed decisions, separately from the measured search."""
import hashlib,math,sys
from pathlib import Path
import numpy as np
from coincidence import SINGLE,PAIR
from phase2_compare import measure
from differences import table,diffs
from summary import load,save
D=Path('phase5')

def array(path,key):
    return np.memmap(path,dtype=SINGLE if key in ('H1','L1') else PAIR,mode='r')
def ref(backend,key,k):
    p=Path('phase3/large/gpu64' if backend=='gpu' else 'phase2/cpp64')
    r=array(Path(str(p)+'_'+key+'.bin'),key)
    if key in ('H1','L1'):
        r=r[:np.searchsorted(r['trial'],0)]
        if k==15:r=r[r['k']<15]
    return r
def ok(d):
    assert not d['missing'] and not d['extra'] and not d.get('order_positions_different',d.get('order_diff'))
    assert not d.get('errors') and not d.get('veto_changes')
    assert all(v['bad']==0 for v in d.get('fields',{}).values())

def verify_case(k,i,kind,live):
    path=D/'runs'/f'{k}-{i}-{kind}'
    base=Path('phase4/runs')/f'{k}-1-gpu'
    meta=load(path/'result.json')
    rec={}
    first=load(base/'result.json')
    assert meta['candidates']==first['candidates']
    assert meta['far_floor']==86400/1342120
    streams={}
    for d in ('H1','L1'):
        w=load(path/f'{d}.json')
        refw=load(f"phase3/bench/{k}-64-{'full' if kind!='cpu' else 'cpp'}-1.json")['workers'][d]
        assert w['cpu']=={'H1':5,'L1':6}[d] and w['batch']==(5 if k==15 else 8)
        assert w['affinity'][0]==[w['cpu']]
        if kind=='cpu':assert len(w['affinity'])==1
        assert w['checksum']==refw['warm_checksum'] and w['sha256']==refw['sha256']
        assert w['psd_sha256']==hashlib.sha256(np.load(f'hour/{d}_psd.npy')).hexdigest()
        assert w['frames']==225 and w['blind_frames']==220 and w['filters']==225*k
        r=array(path/f'{d}.bin',d)
        assert len(r)==w['singles'] and (r['chi']>3).sum()==w['rejected']
        assert (r['trial']==-1).all() and (r['k']>=0).all() and (r['k']<k).all()
        assert (r['snr']>=4).all() and live[r['t']//1024].all()
        keys=r['k'].astype('i8')*2**22+r['t']
        order=keys.argsort()
        keys=keys[order]
        assert (np.diff(keys)>0).all()
        streams[d]=(r,keys,order)
        if kind=='device':
            flags=np.fromfile(path/f'{d}.reject',dtype='u1')
            assert np.array_equal(flags,r['chi']>3)
            assert np.array_equal(flags,array(base/f'{d}.bin',d)['chi']>3)
        rec[d]=measure(r,array(base/f'{d}.bin',d),True,64)
        # Canonical signed little-endian words for identities, excluding floats.
        signature=np.column_stack((r['k'],r['t'],r['chi']>3)).astype('<i4',copy=False)
        rec[d]['identity_veto_sha256']=hashlib.sha256(signature).hexdigest()
        del signature
        rec[d+'_reference']=measure(r,ref('gpu',d,k),True,64)
        rec[d+'_phase2']=measure(r,ref('cpu',d,k),True,64)
    slide=table(path/'slides.csv')
    assert [int(r['shift_s']) for r in slide]==list(range(-200,201))
    assert all(int(r['seconds'])==live_overlap[int(r['shift_s'])] for r in slide)
    seconds=sum(int(r['seconds']) for r in slide if int(r['shift_s']))
    assert seconds==meta['slide_s']==1342120 and meta['live_s']==3520
    rec['slides']=diffs(slide,table(base/'slides.csv'),['shift_s'],64)
    if k==1000:rec['slides_reference']=diffs(slide,table('phase3/large/gpu64_slides.csv'),['shift_s'],64)
    for m in ('raw','veto'):
        r=array(path/f'{m}.bin',m)
        basepairs=array(base/f'{m}.bin',m)
        rec[m]=measure(r,basepairs,False,64)
        signature=np.column_stack([r[f] for f in ('s','k','h','l')]).astype('<i4',copy=False)
        rec[m]['identity_sha256']=hashlib.sha256(signature).hexdigest()
        del signature
        if len(r)==len(basepairs):
            rec[m]['rank_numerically_different']=int(np.count_nonzero(r['rank']!=basepairs['rank']))
            rec[m]['exact_identities_and_order']=all(np.array_equal(r[f],basepairs[f]) for f in ('s','k','h','l'))
            assert rec[m]['exact_identities_and_order']
        if k==1000:
            rec[m+'_reference']=measure(r,ref('gpu',m,k),False,64)
            rec[m+'_phase2']=measure(r,ref('cpu',m,k),False,64)
        # Check both members and reconstruct each score from the stored singles.
        scores=[]
        for d,tick in [('H1','h'),('L1','l')]:
            singles,keys,order=streams[d]
            key=r['k'].astype('i8')*2**22+r[tick]
            idx=keys.searchsorted(key)
            assert np.array_equal(keys[idx],key)
            found=singles[order[idx]]
            if m=='veto':assert (found['chi']<=3).all()
            scores.append(found['rw' if m=='veto' else 'snr'])
        assert np.array_equal(r['rank'],np.fromiter(map(math.hypot,*scores),float,count=len(r)))
        shifts=r['s'].astype('i4')
        assert (np.diff(shifts)>=0).all()
        assert np.bincount(shifts+200,minlength=401).tolist()==[int(v[m]) for v in slide]
        assert (abs(r['h']-r['l']-shifts*1024)<=12).all()
        assert live[r['h']//1024].all() and live[r['l']//1024].all()
        assert live[r['h']//1024-shifts].all() and live[r['l']//1024+shifts].all()
        for shift in range(-200,201):
            lo,hi=np.searchsorted(shifts,[shift,shift+1])
            assert np.all(np.diff(r['rank'][lo:hi])<=0)
            assert np.all(np.diff(np.sort(r['h'][lo:hi]))>256)
        fg=r[shifts==0]
        bg=r['rank'][shifts!=0]
        result=table(path/f'{m}_foreground.csv')
        assert len(result)==len(fg)==meta[m]['foreground'] and len(bg)==meta[m]['background']
        for p,x in zip(fg,result):
            assert (int(x['k']),int(x['h']),int(x['l']),float(x['rank']))==(p['k'],p['h'],p['l'],p['rank'])
            tail=int(np.count_nonzero(bg>=p['rank']))
            assert int(x['tail'])==tail and float(x['far_day'])==(1+tail)*86400/seconds
        assert meta[m]['passing']==sum(float(x['far_day'])<=1 for x in result)
        assert meta[m]['max_score']==max(float(x['rank']) for x in result)
        assert meta[m]['min_far']==min(float(x['far_day']) for x in result)
        rec[m+'_fg']=diffs(result,table(base/f'{m}_foreground.csv'),['k','h','l'],64)
        canonical=''.join(','.join(p[f] for f in ('k','h','l','tail','far_day'))+'\n' for p in result)
        rec[m+'_fg']['far_sha256']=hashlib.sha256(canonical.encode('ascii')).hexdigest()
        for name in ('gpu','cpu'):
            q=table(Path('phase4/runs')/f'{k}-1-{name}'/f'{m}_foreground.csv')
            def exact(rows):return [(p['k'],p['h'],p['l'],p['lag_ms'],p['tail'],p['far_day']) for p in rows]
            assert exact(q)==exact(result)
            rec[m+'_fg'][name+'_exact_fars']=len(q)
        if k==1000:
            rec[m+'_fg_reference']=diffs(result,table(f'phase3/large/gpu64_{m}_foreground.csv'),['k','h','l'],64)
    return rec
if __name__=='__main__':
    assert __debug__
    live=np.zeros(4096,bool)
    for t in load('hour/metadata.json')['blind']:live[t+8:t+24]=True
    assert live.sum()==3520
    live_set=set(np.flatnonzero(live))
    live_overlap={s:len(live_set.intersection({v+s for v in live_set})) for s in range(-200,201)}
    checks={}
    partial=bool(sys.argv[1:])
    for k in (15,1000):
        for i in (1,2,3):
            for kind in ('device','gpu','cpu'):
                tag=f'{k}-{i}-{kind}'
                if partial and tag not in sys.argv[1:]:continue
                checks[tag]=verify_case(k,i,kind,live)
                if not partial:save(D/'checks.json',checks)
                for v in checks[tag].values():ok(v)
                print(tag,'verified',flush=True)
    assert len(checks)==(len(sys.argv)-1 if partial else 18)
    if not partial:
        for k in (15,1000):
            for i in (1,2,3):
                a=D/'runs'/f'{k}-{i}-device'
                for kind in ('gpu','cpu'):
                    b=D/'runs'/f'{k}-{i}-{kind}'
                    assert (a/'slides.csv').read_bytes()==(b/'slides.csv').read_bytes()
                    for m in ('raw','veto'):
                        left,right=[array(q/f'{m}.bin',m) for q in (a,b)]
                        assert all(np.array_equal(left[f],right[f]) for f in ('s','k','h','l'))
                        def fars(q):return [(p['k'],p['h'],p['l'],p['tail'],p['far_day']) for p in table(q/f'{m}_foreground.csv')]
                        assert fars(a)==fars(b)
        common={}
        for k in (15,1000):
            signatures={}
            for key,val in checks.items():
                if key.split('-')[0]!=str(k):continue
                for stream,stat in val.items():
                    for field,v in stat.items():
                        if field.endswith('_sha256'):
                            assert signatures.setdefault(stream+'_'+field,v)==v
            assert len(signatures)==6
            common[str(k)]=signatures
        save(D/'identities.json',common)
        print('Direct comparison of all six triplets passed for both branches.')
