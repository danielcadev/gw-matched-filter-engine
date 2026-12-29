"""Three complete matched routes. Attribute overlapped work only to the last detector."""
from pathlib import Path
import statistics as st
from summary import load,save,write,spread
D=Path('phase5')
KINDS=('device','gpu','cpu')
def process(run):
    t=load(run/'timing.json')
    s=load(run/'stages.json')
    h,l=workers=[load(run/f'{d}.json') for d in ('H1','L1')]
    assert t['kind']==s['kind'] and t['k']==s['k']
    assert t['filters']==h['filters']+l['filters']==450*t['k']
    f=max(workers,key=lambda a:a['end'])
    a=t['samples']
    delta=[y-x for x,y in zip(a[0]['ticks']['cpu'],a[-1]['ticks']['cpu'])]
    host=(sum(delta)-delta[3]-delta[4])/t['os_tick_hz']
    epoch=a[-1]['at']-a[0]['at']
    row={k:t[k] for k in ('name','kind','rep','k','wall_s','data_to_far_s','filters','per_s','cpu_s')}
    row.update(utc=a[0]['utc'],critical=f['det'],startup_close_s=t['wall_s']-s['data_to_far_s'],
               read_mask_s=s['read_mask_s'],bank_s=s['bank_s'],workers_wall_s=s['workers_wall_s'],
               worker_other_s=s['workers_wall_s']-f['total_s'])
    for k in ('conditioning_s','weight_bands_hash_s','plan_upload_s','warmup_s','write_s','scan_misc_s','close_s'):
        row[k]=f[k]
    for k in ('pairing_s','cluster_veto_s','far_output_s','post_s'):
        row[k]=s[k]
    row['preparation_s']=sum(row[k] for k in ('read_mask_s','bank_s','conditioning_s','weight_bands_hash_s','plan_upload_s'))
    if t['kind']=='device':
        row['filter_peaks_chi_s']=f['gpu_scan_s']
        row['D2H_bytes']=sum(w['scan_D2H_bytes'] for w in workers)
    else:
        row['filter_peaks_chi_s']=sum(f[k] for k in ('filter_transfer_s','peaks_s','chi_reweight_s'))
        row['D2H_bytes']=t['filters']*32768*16*2 if t['kind']=='gpu' else 0
    row['other_s']=sum(row[k] for k in ('startup_close_s','worker_other_s','scan_misc_s','close_s','write_s'))
    total=sum(row[k] for k in ('preparation_s','warmup_s','filter_peaks_chi_s','post_s','other_s'))
    assert abs(total-t['wall_s'])<1e-7
    row.update(peak_worker_MiB=max(h['peak_MiB'],l['peak_MiB']),parent_peak_MiB=s['parent_peak_MiB'],
               allocated_vram_MiB=(h['vram_bytes']+l['vram_bytes'])/2**20,
               other_busy_cores=(host-t['cpu_s'])/epoch,min_mem_MiB=min(x['MemAvailable'] for x in a)/1024,
               min_disk_GiB=min(x['free_GiB'] for x in a),load1_min=min(x['load'][0] for x in a),
               load1_max=max(x['load'][0] for x in a),gpu_busy_mean_pct=st.mean(x['gpu_busy_percent'] for x in a),
               gpu_busy_peak_pct=max(x['gpu_busy_percent'] for x in a),vram_peak_MiB=max(x['mem_info_vram_used'] for x in a)/2**20,
               input_seconds_per_s=3600/t['wall_s'],blind_seconds_per_s=3520/t['wall_s'],
               post_pct=100*s['post_s']/t['wall_s'])
    return row
def ratio(values,ref):
    return dict(factor=ref/values,saved_pct=100*(1-values/ref),saved_s=ref-values)
def main():
    rows=[]
    results={}
    historic=load('phase4/summary.json')
    for k in (15,1000):
        groups={}
        for kind in KINDS:
            name=f'{k}-{kind}'
            group=groups[kind]=[process(D/'runs'/f'{k}-{i}-{kind}') for i in (1,2,3)]
            rows.extend(group)
            result=results[name]={field:spread([r[field] for r in group]) for field in group[0]
                                 if field not in ('name','kind','rep','k','critical','utc')}
            print(name,result['wall_s'],'critical',[r['critical'] for r in group])
        for kind in ('gpu','cpu'):
            ratios=results[f'{k}-vs-{kind}']={}
            for field in ('wall_s','data_to_far_s','filter_peaks_chi_s'):
                current=[r[field] for r in groups['device']]
                base=[r[field] for r in groups[kind]]
                ratios[field]=dict(**ratio(st.median(current),st.median(base)),
                                   by_round=[b/a for a,b in zip(current,base)])
                if field!='filter_peaks_chi_s':
                    old=historic[f'{k}-{kind}'][field]['median']
                    ratios[field]['archived']=dict(**ratio(st.median(current),old),prior_s=old)
            print(k,kind,ratios['wall_s'])
    save(D/'summary.json',results)
    write(D/'passes.csv',rows)
if __name__=='__main__':main()
