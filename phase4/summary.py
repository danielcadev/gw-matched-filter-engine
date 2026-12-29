"""Aggregate matched repetitions and itemize the actual critical detector path."""
import json,csv,sys,statistics as st
from pathlib import Path
from bench_summary import spread
D=Path('phase4')
def load(p):
    return json.loads(Path(p).read_text())
def save(p,v):
    p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def write(p,rows):
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def process(run):
    t=load(run/'timing.json')
    s=load(run/'stages.json')
    h,l=[load(run/f'{d}.json') for d in ('H1','L1')]
    finish=max((h,l),key=lambda d:d['end'])
    a=t['samples']
    delta=[y-x for x,y in zip(a[0]['ticks']['cpu'],a[-1]['ticks']['cpu'])]
    host=(sum(delta)-delta[3]-delta[4])/t['os_tick_hz']
    epoch=a[-1]['at']-a[0]['at']
    row={k:t[k] for k in ('name','kind','rep','k','wall_s','data_to_far_s','filters','per_s','cpu_s')}
    row.update(utc=a[0]['utc'],critical=finish['det'],startup_close_s=t['wall_s']-s['data_to_far_s'],
            read_mask_s=s['read_mask_s'],bank_s=s['bank_s'],workers_wall_s=s['workers_wall_s'],
            worker_other_s=s['workers_wall_s']-finish['total_s'])
    for k in ['conditioning_s','weight_bands_hash_s','plan_upload_s','warmup_s','filter_transfer_s','peaks_s','chi_reweight_s','write_s','scan_misc_s','close_s']:
        row[k]=finish[k]
    for k in ['pairing_s','cluster_veto_s','far_output_s','post_s']:row[k]=s[k]
    row['other_post_s']=s['post_s']-sum(s[k] for k in ('pairing_s','cluster_veto_s','far_output_s'))
    row.update(peak_worker_MiB=max(h['peak_MiB'],l['peak_MiB']),parent_peak_MiB=s['parent_peak_MiB'],
          allocated_vram_MiB=(h['vram_bytes']+l['vram_bytes'])/2**20,
          other_busy_cores=(host-t['cpu_s'])/epoch,min_mem_MiB=min(x['MemAvailable'] for x in a)/1024,
          min_disk_GiB=min(x['free_GiB'] for x in a),load1_min=min(x['load'][0] for x in a),
          load1_max=max(x['load'][0] for x in a),gpu_busy_mean_pct=st.mean(x['gpu_busy_percent'] for x in a),
          gpu_busy_peak_pct=max(x['gpu_busy_percent'] for x in a),vram_peak_MiB=max(x['mem_info_vram_used'] for x in a)/2**20)
    row['search_fraction_pct']=100*(row['peaks_s']+row['chi_reweight_s'])/row['wall_s']
    row['wall_without_warmup_s']=row['wall_s']-row['warmup_s']
    row['hours_per_wall_hour']=3600/row['wall_s']
    row['blind_seconds_per_wall_s']=3520/row['wall_s']
    components=('startup_close_s','read_mask_s','bank_s','worker_other_s','conditioning_s','weight_bands_hash_s',
       'plan_upload_s','warmup_s','filter_transfer_s','peaks_s','chi_reweight_s','write_s','scan_misc_s','close_s','post_s')
    assert abs(sum(row[k] for k in components)-t['wall_s'])<1e-7
    return row
def main():
    sizes=[int(x) for x in sys.argv[1:]] or [15,1000]
    allrows=[]
    summary={}
    for k in sizes:
        groups={}
        for kind in ['gpu','cpu']:
            rows=[process(D/'runs'/f'{k}-{i}-{kind}') for i in (1,2,3)]
            allrows.extend(rows)
            groups[kind]=rows
            rec={key:spread([r[key] for r in rows]) for key in rows[0]
                 if key not in ('name','kind','rep','k','critical','utc')}
            summary[f'{k}-{kind}']=rec
            print(k,kind,'wall',rec['wall_s'],'critical',[x['critical'] for x in rows])
        ratios={}
        for key in ('wall_s','data_to_far_s','wall_without_warmup_s','filter_transfer_s'):
            g=[r[key] for r in groups['gpu']]
            c=[r[key] for r in groups['cpu']]
            ratios[key]=dict(cpu_over_gpu=st.median(c)/st.median(g),saved_pct=100*(1-st.median(g)/st.median(c)),
                  saved_s=st.median(c)-st.median(g),by_pair=[x/y for x,y in zip(c,g)])
        summary[f'{k}-ratios']=ratios
        print(k,ratios)
    if len(sizes)==2:
        save(D/'summary.json',summary)
        write(D/'passes.csv',allrows)
if __name__=='__main__':main()
