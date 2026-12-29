"""Offline product checks. Report scientific disagreements without discarding data."""
from pathlib import Path
import csv,hashlib,json,math,subprocess
import numpy as np
from differences import table
from phase2_compare import records
from coincidence import D,NAMES,stream
from prepare import digest
def load(path):
    return json.loads(Path(path).read_text())
def numeric(path,expected):
    report=load(path)
    for name,v in report.items():
        assert v['n']>0 and np.isfinite(v['max_abs']) and np.isfinite(v['rms'])
        if 'vs_pycbc' in name:assert v['n']==expected
    print(path,'pointwise violations',{k:v['bad'] for k,v in report.items() if v['bad']})
def verify_hour():
    meta=load('hour/metadata.json')
    assert meta['live_s']==3600 and meta['central_gps']==[1126257663,1126261263]
    bank=np.load('hour/bank.npy',mmap_mode='r')
    assert bank.shape==(1000,13441)
    ids=table('hour/bank.csv')
    assert len({(r['m1'],r['m2'],r['spin']) for r in ids})==1000
    assert len({r['sha256_c128'] for r in ids})==1000
    for i,r in enumerate(ids):assert hashlib.sha256(bank[i]).hexdigest()==r['sha256_c128']
    live=np.zeros(4096,bool)
    for t in meta['blind']:live[t+8:t+24]=True
    assert live.sum()==3520 and not live[2024:2072].any()
    for d in ('H1','L1'):
        assert digest(Path('hour')/(d+'.h5'))==meta['inputs'][d]['sha256']
        f=np.load(f'hour/{d}_frames.npy',mmap_mode='r')
        assert f.shape==(225,13441) and np.isfinite(f).all()
        assert len({hashlib.sha256(row).digest() for row in f})==225
        assert np.all(np.load(f'hour/{d}_psd.npy')>0)
        numeric(D/f'numeric_{d}.json',87*1000*32768)
    return live
def verify_backend(name,live):
    info=load(D/f'{name}_summary.json')
    slides=table(D/f'{name}_slides.csv')
    assert [int(x['shift_s']) for x in slides]==list(range(-200,201))
    seconds=0
    for r in slides:
        s=int(r['shift_s'])
        overlap=sum(bool(live[t-s]) for t in np.flatnonzero(live) if 0<=t-s<len(live))
        assert int(r['seconds'])==overlap
        if s:seconds+=overlap
    assert info['slide_s']==seconds
    trials=load('hour/trials.json')
    assert len(trials)==84
    table_trials=table(D/f'{name}_trials.csv')
    assert len(table_trials)==168
    singles={}
    for d in ('H1','L1'):
        rows=stream(name,d)
        assert rows['k'].min()>=0 and rows['k'].max()<1000 and rows['snr'].min()>=4
        assert np.isfinite(rows['snr']).all() and np.isfinite(rows['chi']).all() and (rows['chi']>=0).all()
        assert live[rows['t']//1024].all() and (np.diff(rows['trial'])>=0).all()
        raw=rows[rows['trial']==-1]
        assert len(raw)==info[d]['singles'] and (raw['chi']>3).sum()==info[d]['rejected']
        key=raw['k'].astype('i8')*2**22+raw['t']
        order=np.argsort(key)
        singles[d]=(key[order],raw[order])
        assert np.all(np.diff(key[order])>0)
    for mode in ('raw','veto'):
        rows=records(name,mode)
        assert np.all(np.diff(rows['s'])>=0)
        assert np.bincount(rows['s']+200,minlength=401).tolist()==[int(x[mode]) for x in slides]
        for i in range(0,len(rows),50000):
            part=rows[i:i+50000]
            s=part['s'].astype('i4')
            assert (abs(part['h']-part['l']-s*1024)<=12).all()
            assert live[part['h']//1024-s].all() and live[part['l']//1024+s].all()
            score=np.zeros(len(part))
            for d,t in [('H1','h'),('L1','l')]:
                keys,source=singles[d]
                q=part['k'].astype('i8')*2**22+part[t]
                idx=np.searchsorted(keys,q)
                assert (keys[idx]==q).all()
                chi=source['chi'][idx]
                rho=source['snr'][idx]
                if mode=='veto':
                    assert (chi<=3).all()
                    rho=rho/np.maximum(1.,(1+chi**3)/2)**(1/6)
                score+=rho**2
            np.testing.assert_allclose(part['rank'],np.sqrt(score),rtol=1e-12,atol=0)
        for s in range(-200,201):
            lo,hi=np.searchsorted(rows['s'],[s,s+1])
            group=rows[lo:hi]
            assert np.all(np.diff(group['rank'])<=0) and np.all(np.diff(np.sort(group['h']))>256)
        bg=np.sort(rows['rank'][rows['s']!=0])
        fg=rows[rows['s']==0]
        assert len(bg)==info[mode]['background'] and len(fg)==info[mode]['foreground']
        csvfg=table(D/f'{name}_{mode}_foreground.csv') if len(fg) else []
        assert len(csvfg)==len(fg)
        for r,p in zip(csvfg,fg):
            assert (int(r['k']),int(r['h']),int(r['l']),float(r['rank']))==(p['k'],p['h'],p['l'],p['rank'])
            tail=len(bg)-np.searchsorted(bg,p['rank'])
            assert tail==int(r['tail']) and (tail+1)*86400/seconds==float(r['far_day'])
        assert sum(float(x['far_day'])<=1 for x in csvfg)==info[mode]['passing']
        subset=[r for r in table_trials if r['mode']==mode]
        assert [int(r['id']) for r in subset]==list(range(84))
        for trial,r in zip(trials,subset):
            found=int(r['best'])>=0
            if found:
                assert max(abs(int(r[d])-trial['t']*1024-trial[d]) for d in ('h','l'))<=51
                assert abs(int(r['h'])-int(r['l']))<=12
                far=(1+len(bg)-np.searchsorted(bg,float(r['rank'])))*86400/seconds
                assert far==float(r['far_day'])
            else:
                assert r['far_day']=='' and float(r['rank'])==0
            assert bool(int(r['passed']))==bool(found and far<=1)
        assert sum(int(r['passed']) for r in subset)==info[mode]['trials']['passed']
        assert sum(int(r['best'])>=0 for r in subset)==info[mode]['trials']['matched']
    print(name,'checked blind provenance, ranks, veto, overlap, clustering, FAR and trials',flush=True)
def main():
    assert __debug__
    subprocess.run(['sha256sum','-c','PLAN.sha256'],check=True)
    assert digest(Path('PLAN.md'))=='30afeaaafadc864ee6679af1286d3039151d100193c1cca9f399b2cbfeab1e28'
    numeric('edge_check.json',0)
    numeric('phase1/numeric.json',1472*15*32768)
    assert len(load('phase1/comparison.json'))==9
    assert len(load('phase2/comparison.json'))==4
    assert len(load('bench/summary.json'))==8 and len(table('bench/passes.csv'))==24
    live=verify_hour()
    for name in NAMES:verify_backend(name,live)
    print('CPU products checked')
if __name__=='__main__':main()
