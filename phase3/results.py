"""Apply unchanged comparison criteria to the two GPU analyses."""
from pathlib import Path
import sys,csv,json
import numpy as np
from validate import SMALL,LARGE,NAMES,P
import coincidence as c,phase2_compare as compare,verify_products as verify
from differences import table,diffs,summary

def save(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def report():
    tests=[('gpu64','cpp64'),('gpu32','cpp32'),('gpu32','cpp64'),('gpu32','gpu64')]
    small={'summary':{k:summary(SMALL/k) for k in NAMES}}
    large={}
    for name,ref in tests:
        bits=int(name[-2:])
        tag=name+'_vs_'+ref
        s=small[tag]={}
        r=large[tag]={}
        first=Path('phase1') if ref.startswith('cpp') else SMALL
        second=Path('phase2') if ref.startswith('cpp') else LARGE
        a,b=SMALL/name,first/ref
        for key in ('psd.npz','run.json'):
            s[key]=(a/key).read_bytes()==(b/key).read_bytes()
        for tab,keys in [('bank','template'),('controls','event'),('injections','event template target trial'),
                ('pairs','event mode shift_s template h_gps l_gps'),('singles','event detector template tick'),
                ('efficiency','template target'),('slides','event shift_s')]:
            s[tab]=diffs(table(a/(tab+'.csv')),table(b/(tab+'.csv')),keys.split(),bits)
        for key in ('H1','L1','raw','veto'):
            single=key in ('H1','L1')
            data=[np.memmap(d/f'{k}_{key}.bin',mode='r',dtype=c.SINGLE if single else c.PAIR)
                  for d,k in ((LARGE,name),(second,ref))]
            r[key]=compare.measure(*data,single,bits)
        for tab,keys in [('trials','id mode'),('slides','shift_s'),('raw_foreground','k h l'),('veto_foreground','k h l')]:
            paths=[LARGE/f'{name}_{tab}.csv',second/f'{ref}_{tab}.csv']
            r[tab]=diffs(*(table(p) if p.exists() else [] for p in paths),keys.split(),bits)
        for which,d in [('small',s),('large',r)]:
            for key,x in d.items():
                if type(x)!=dict:
                    assert x
                    continue
                print(tag,which,key,'missing',len(x['missing']),'extra',len(x['extra']),
                   'order',x.get('order_positions_different',x.get('order_diff')),
                   'exceptions',{k:len(v) for k,v in x.get('errors',{}).items()},
                   'violations',sum(v['bad'] for v in x.get('fields',{}).values()))
        save(SMALL/'comparison.json',small)
        save(LARGE/'comparison.json',large)
    print(small['summary'])

def checks():
    c.D=compare.D=verify.D=LARGE
    live=np.zeros(4096,bool)
    for t in verify.load('hour/metadata.json')['blind']:live[t+8:t+24]=True
    assert live.sum()==3520
    for name in NAMES:verify.verify_backend(name,live)
    for case,paths,n in [('small',[SMALL/'numeric.json'],1472*15*32768),
                         ('large',[LARGE/f'numeric_{d}.json' for d in ('H1','L1')],87*1000*32768)]:
        vals=[verify.load(p) for p in paths]
        out={}
        for key in vals[0]:
            a=[v[key] for v in vals]
            assert all(x['n']==n for x in a)
            out[key]=dict(n=n*len(a),max_abs=max(x['max_abs'] for x in a),rms=(sum(x['rms']**2 for x in a)/len(a))**.5,
                          worst_ratio=max(x['worst_ratio'] for x in a),bad=sum(x['bad'] for x in a),
                          nonfinite=sum(x['nonfinite'] for x in a))
        save(P/case/'errors.json',out)
        print(case,out)
if __name__=='__main__':
    if sys.argv[1]=='pairs':
        c.D=LARGE
        for name in NAMES:c.analyze(name)
    elif sys.argv[1]=='compare':report()
    elif sys.argv[1]=='check':checks()
    else:raise ValueError('expected pairs, compare or check')
