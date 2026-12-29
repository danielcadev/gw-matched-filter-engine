"""Validate workload, compare checksum reproducibility and summarize new measurements."""
from pathlib import Path
from itertools import product
import csv,json,statistics as st
from bench_summary import spread
B=Path('phase3/bench')
def load(p):
    return json.loads(p.read_text())
def main():
    rows=[]
    hashes={}
    checks={}
    for k,bits,rep,kind in product((15,1000),(64,32),(1,2,3),('cpp','full','compact')):
        v=load(B/f'{k}-{bits}-{kind}-{rep}.json')
        assert v['filters']==k*450 and v['wall_s']>0
        snaps=v['sampling']
        w=v['workers']
        cpu=sum(x['cpu_s'] for x in w.values())
        delta=[y-x for x,y in zip(snaps[1]['ticks']['cpu'],snaps[-1]['ticks']['cpu'])]
        busy=(sum(delta)-delta[3]-delta[4])/v['os_tick_hz']
        elapsed=snaps[-1]['at']-snaps[1]['at']
        inside=[x for x in snaps if min(a['start'] for a in w.values())<=x['at']<=max(a['end'] for a in w.values())]
        row=dict(k=k,bits=bits,kind=kind,rep=rep,utc=snaps[1]['utc'],wall_s=v['wall_s'],per_s=v['per_s'],
                 cpu_s=cpu,other_cores_est=(busy-cpu)/elapsed,load1=snaps[1]['load'][0],
                 gpu_busy_pct=st.mean(x['gpu_busy_percent'] for x in inside) if inside else None,
                 peak_device_used_MiB=max(x['mem_info_vram_used'] for x in snaps)/2**20,
                 min_disk_GiB=min(x['free_GiB'] for x in snaps),min_mem_MiB=min(x['MemAvailable'] for x in snaps)/1024,
                 gpu_buf_MiB=sum(x['gpu_bytes'] for x in w.values())/2**20,
                 d2h_GiB=sum(x['timed_D2H_bytes'] for x in w.values())/2**30)
        for d,r in w.items():
            assert r['cpu']=={'H1':5,'L1':6}[d] and r['affinity'][0]==str(r['cpu'])
            assert r['warm_frames']==2 and r['filters']==k*225 and r['batch']==(5 if k==15 else 8)
            assert r['sha256']==hashes.setdefault((k,bits,d),r['sha256'])
            key=(k,bits,d,kind=='cpp')
            check=[r['checksum'],r['warm_checksum']]
            assert check==checks.setdefault(key,check),(key,rep,kind)
            if kind=='cpp':
                assert r['threads']==1
                old=load(Path('bench')/f'{k}-{bits}-cpp-{rep}.json')['workers'][d]
                assert check==[old['checksum'],old['warm_checksum']]
            for f in ('threads','wall_s','per_s','cpu_s','imports_s','read_weight_s','plan_upload_s','warmup_s','peak_RSS_KiB'):
                row[d+'_'+f]=r[f]
        rows.append(row)
    with (B/'runs.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    summary={}
    for k,bits in product((15,1000),(64,32)):
        group=[r for r in rows if r['k']==k and r['bits']==bits]
        cpu=[r['wall_s'] for r in group if r['kind']=='cpp']
        for kind in ('cpp','full','compact'):
            cases=[r for r in group if r['kind']==kind]
            record={f:spread([r[f] for r in cases]) for f in ('wall_s','per_s','cpu_s','H1_wall_s','L1_wall_s','H1_per_s','L1_per_s','other_cores_est')}
            obs=[r['gpu_busy_pct'] for r in cases if r['gpu_busy_pct'] is not None]
            record.update(ratio_medians=st.median(cpu)/record['wall_s']['median'],
                          paired_ratios=[t/r['wall_s'] for t,r in zip(cpu,cases)],
                          peak_RSS_MiB=max(r[d+'_peak_RSS_KiB'] for r in cases for d in ('H1','L1'))/1024,
                          allocation_MiB=cases[0]['gpu_buf_MiB'],d2h_GiB=cases[0]['d2h_GiB'],
                          median_gpu_busy_pct=st.median(obs) if obs else None)
            for f in ('plan_upload_s','warmup_s','read_weight_s','threads'):
                record[f]=spread([r[d+'_'+f] for r in cases for d in ('H1','L1')])
            summary[f'{k}-{bits}-{kind}']=record
            print(k,bits,kind,'seconds',*[round(record['wall_s'][q],5) for q in ('median','minimum','maximum')],
                  'rate',round(record['per_s']['median'],2),'ratio',round(record['ratio_medians'],3),
                  'RSS',round(record['peak_RSS_MiB'],1),'VRAM',round(record['allocation_MiB'],1))
    (B/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('Verified hashes, inputs, equal compact/full checksums and repeated phase 2 CPU checksums on',len(rows),'runs')
if __name__=='__main__':main()
