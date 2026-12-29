"""Summarize the measured passes. No extrapolation from the smaller bank."""
import csv,json,statistics as st
from pathlib import Path
from itertools import product
D=Path('bench')

def spread(v):
    med=st.median(v)
    return dict(median=med,minimum=min(v),maximum=max(v),sd=st.stdev(v),
                mad=st.median(abs(x-med) for x in v))

def summarize():
    rows=[]
    raw=[]
    checks={}
    for k,bits,kind in product((15,1000),(64,32),('cpp','pycbc')):
        passes=[json.loads((D/f'{k}-{bits}-{kind}-{i}.json').read_text()) for i in (1,2,3)]
        for p in passes:
            assert p['filters']==k*450
            snaps=p['sampling']
            first,last=snaps[1],snaps[-1]
            delta=[y-x for x,y in zip(first['ticks']['cpu'],last['ticks']['cpu'])]
            host=(sum(delta)-delta[3]-delta[4])/p['os_tick_hz']
            elapsed=last['at']-first['at']
            cpu=sum(r['cpu_s'] for r in p['workers'].values())
            row=dict(templates=k,bits=bits,engine=kind,rep=p['repetition'],at=first['utc'],
                     wall_s=p['wall_s'],per_s=p['per_s'],cpu_s=cpu,host_busy_cores=host/elapsed,
                     other_busy_cores=(host-cpu)/elapsed,load1=first['load'][0],
                     min_mem_MiB=min(s['MemAvailable'] for s in snaps)/1024,
                     min_free_GiB=min(s['free_GiB'] for s in snaps))
            for det,r in p['workers'].items():
                assert r['filters']==225*k and r['implementation']==kind and r['bits']==bits
                assert r['threads']==r['threads_end']==1 and r['warm_frames']==2
                assert r['cpu']=={'H1':5,'L1':6}[det]
                c=(r['checksum'],r['warm_checksum'])
                key=(k,bits,det)
                assert checks.setdefault(key,c)==c, (key,c,checks[key])
                for field in ('per_s','wall_s','cpu_s','imports_s','read_weight_s','plan_s','warmup_s','peak_RSS_KiB'):
                    row[det+'_'+field]=r[field]
            raw.append(row)
        workers=[r for p in passes for r in p['workers'].values()]
        group=raw[-3:]
        result=dict(templates=k,bits=bits,engine=kind,
                    combined_s=spread([p['wall_s'] for p in passes]),
                    combined_rate=spread([p['per_s'] for p in passes]),
                    peak_RSS_MiB=max(r['peak_RSS_KiB'] for r in workers)/1024,
                    other_busy_cores=spread([r['other_busy_cores'] for r in group]),
                    worker_preparation_s=spread([r['read_weight_s']+r['plan_s'] for r in workers]),
                    worker_warmup_s=spread([r['warmup_s'] for r in workers]))
        for det in ('H1','L1'):
            result[det]={f:spread([p['workers'][det][f] for p in passes]) for f in
                         ('wall_s','per_s','cpu_s','process_util','peak_RSS_KiB','imports_s','read_weight_s','plan_s')}
        rows.append(result)
        print(k,bits,kind,result['combined_s'],round(result['combined_rate']['median'],2),
              round(result['peak_RSS_MiB'],1),'other cores',round(result['other_busy_cores']['median'],2))
    with (D/'passes.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(raw[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(raw)
    (D/'summary.json').write_text(json.dumps(rows,indent=2)+'\n')
    print('Equal central-sample checksums for all 48 workers at matching precision.')
if __name__=='__main__':summarize()
