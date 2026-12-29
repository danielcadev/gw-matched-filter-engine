"""Compare every replay row by physical identity, retaining decision and order changes."""
import csv, json, math
from pathlib import Path
from numeric import bounds
D=Path('phase1')
def table(p):
    with open(p) as f: return list(csv.DictReader(f))
def diffs(left,right,keys,bits):
    def key(r): return tuple(r[x] for x in keys)
    L={key(r):r for r in left}
    R={key(r):r for r in right}
    assert len(L)==len(left) and len(R)==len(right)
    d=dict(actual=len(left),ref=len(right),missing=sorted(R.keys()-L.keys()),
           extra=sorted(L.keys()-R.keys()),order_diff=sum(key(u)!=key(v) for u,v in zip(left,right)),
           errors={},max_abs={})
    for k in sorted(R.keys() & L.keys()):
        for field,y in R[k].items():
            x=L[k][field]
            if x==y:continue
            if field in ('snr','chi','rank','h_snr','l_snr','h_chi','l_chi','network','reweighted') and x and y:
                a,b=bounds(bits,field.endswith('chi'))
                delta=abs(float(x)-float(y))
                d['max_abs'][field]=max(d['max_abs'].get(field,0),delta)
                if math.isfinite(delta) and delta<=a+b*abs(float(y)):continue
            d['errors'].setdefault(field,[]).append([k,x,y])
    return d

def summary(p):
    trials=table(p/'injections.csv')
    pairs=table(p/'pairs.csv')
    singles=table(p/'singles.csv')
    s=dict(controls=sum(int(r['recovered']) for r in table(p/'controls.csv')),
            singles=len(singles),rejected=sum(float(r['chi'])>3 for r in singles),
            trials=len(trials),recovered=sum(int(r['best'])>=0 for r in trials),
            passed=sum(int(r['passed']) for r in trials))
    for mode in ('raw','veto'):
        fg=[r for r in pairs if r['mode']==mode and r['shift_s']=='0']
        bg=[r for r in pairs if r['mode']==mode and r['shift_s']!='0']
        s[mode]=dict(foreground=len(fg),background=len(bg),passed=sum(float(r['far_day'])<=1 for r in fg),
                     min_far=min((float(r['far_day']) for r in fg),default=None))
    return s

def main():
    original=Path('results')
    names=('pycbc64','cpp64','pycbc32','cpp32')
    keys=dict(bank='template',controls='event',injections='event template target trial',
        pairs='event mode shift_s template h_gps l_gps',singles='event detector template tick',
        efficiency='template target',slides='event shift_s')
    data={'summary':{'audit':summary(original),**{name:summary(D/name) for name in names}}}
    for name,ref in ([(n,'audit') for n in names]+[('cpp64','pycbc64'),('cpp32','pycbc32'),('cpp32','pycbc64'),('pycbc32','pycbc64')]):
        p=D/name
        q=original if ref=='audit' else D/ref
        results=data[name+'_vs_'+ref]={}
        for key in ('psd.npz','run.json'):
            results[key]=(p/key).read_bytes()==(q/key).read_bytes()
        for tab,fields in keys.items():
            d=diffs(table(p/(tab+'.csv')),table(q/(tab+'.csv')),fields.split(),int(name[-2:]))
            results[tab]=d
            if d['missing'] or d['extra'] or d['order_diff'] or d['errors']:
                print(name,ref,tab,len(d['missing']),len(d['extra']),d['order_diff'],list(d['errors']))
    (D/'comparison.json').write_text(json.dumps(data,indent=2)+'\n')
    print(data['summary'])
if __name__=='__main__':main()
