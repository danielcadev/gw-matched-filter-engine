"""Isolate native pairing and compare both variants with every stored pair."""
import numpy as np
import json,subprocess,time,statistics
from pathlib import Path
from hour55 import mask
from phase2_compare import measure
from coincidence import PAIR
from check5 import ok
from differences import table,diffs
from summary import save,load
from timing import monitor
from admission import wait_for_memory
V=Path('phase6_v2')
def native(inp,out,nt):
    t=time.perf_counter()
    v=json.loads(subprocess.check_output([V/'pairs',inp,out,str(nt)]))
    v['wall_s']=time.perf_counter()-t
    return v
def csvrows(path,mode):
    if not (path/(mode+'.csv')).exists():mode+='_foreground'
    return [{k:v for k,v in row.items() if k!='lag_ms'} for row in table(path/(mode+'.csv'))]
def compare(out,ref):
    q={'slides':diffs(table(out/'slides.csv'),table(ref/'slides.csv'),['shift_s'],64)}
    for m in ('raw','veto'):
        a,b=[np.fromfile(path/(m+'.bin'),dtype=PAIR) for path in (out,ref)]
        q[m]=measure(a,b,False,64)
        q[m]['rank_rounding']=int(np.sum(a['rank']!=b['rank']))
        q[m+'_fg']=diffs(csvrows(out,m),csvrows(ref,m),['k','h','l'],64)
    for d in q.values():ok(d)
    return q
if __name__=='__main__':
    results={}
    for label in ('150914','190412'):
        if label=='150914':
            ref=Path('phase5/runs/1000-1-device')
            full=blind=load('hour/metadata.json')['blind']
        else:
            ref=Path('phase5_5/gpu')
            full=list(range(0,3600,16))
            blind=[t for t in full if t+32<=2856 or t>=2904]
        out=V/'tests'/('pairs'+label)
        out.mkdir(exist_ok=True)
        np.stack([mask(full),mask(blind)]).tofile(out/'mask.bin')
        log=results[label]=dict(samples=[monitor()],trials=[],checks={})
        for i,nt in enumerate([1,2,2,1,1,2]):
            wait_for_memory(2200)
            trial=native(ref,out,nt)
            log['trials'].append(trial)
            log['samples'].append(monitor())
            print(label,i,trial,flush=True)
            if i<2:
                log['checks'][str(nt)]=compare(out,ref)
                print('rank changes',[(m,log['checks'][str(nt)][m]['rank_rounding']) for m in ('raw','veto')],flush=True)
        log['median']={str(n):statistics.median(x['wall_s'] for x in log['trials'] if x['threads']==n) for n in (1,2)}
        print(label,log['median'])
        save(V/'tests/pairs.json',results)
