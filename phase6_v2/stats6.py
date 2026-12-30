"""Non-overlapping wall time, matched repetitions and medians. No outlier removal."""
import os,statistics as st
from bench6 import V,order
from summary import load,save,write

def distribution(v):
    m=st.median(v)
    return dict(values=v,median=m,min=min(v),max=max(v),mad=st.median(abs(x-m) for x in v))
def summarize(label,r,kind):
    out=V/'runs'/f'{label}-{r}-{kind}'
    t=load(out/'time.json')
    stages=load(out/'stages.json')
    assert t['rc']==0 and t['filters']==450000
    h,l=[load(out/(d+'.json')) for d in ('H1','L1')]
    a=t['samples']
    hz=t['os_tick_hz']
    ticks=[y-x for x,y in zip(a[0]['ticks']['cpu'],a[-1]['ticks']['cpu'])]
    busy=(sum(ticks)-ticks[3]-ticks[4])/hz
    dt=a[-1]['at']-a[0]['at']
    wall=t['wall_s']
    assert dt>=wall and min(x['free_GiB'] for x in a)>100
    def peaks(key,scale=1):
        return [f(x[key] for x in a)/scale for f in (min,max)]
    row=dict(hour=label,round=r,kind=kind,utc=a[0]['utc'],wall_s=wall,
        filters_per_s=450000/wall,real_time=3600/wall,data_to_far_s=stages['data_to_far_s'],
        startup_exit_s=wall-stages['data_to_far_s'],read_mask_s=stages['read_mask_s'],bank_s=stages['bank_s'],
        workers_wall_s=stages['workers_wall_s'],scan_h_s=h['scan_s'],scan_l_s=l['scan_s'],
        max_scan_s=max(h['scan_s'],l['scan_s']),post_s=stages['post_s'],cpu_s=t['cpu_s'],
        max_warm_s=max(d.get('warm_s',d.get('warmup_s')) for d in (h,l)),
        min_free_GiB=peaks('free_GiB')[0],min_mem_GiB=peaks('MemAvailable',2**20)[0],
        min_swap_free_MiB=peaks('SwapFree',1024)[0],load1_min=min(x['load'][0] for x in a),
        load1_max=max(x['load'][0] for x in a),max_vram_GiB=peaks('mem_info_vram_used',2**30)[1],
        gpu_busy_min=min(x['gpu_busy_percent'] for x in a),gpu_busy_max=max(x['gpu_busy_percent'] for x in a),
        mean_busy_cpu_cores=busy/dt,other_busy_core_equivalent=(busy-t['cpu_s'])/dt,samples=len(a))
    assert abs(row['read_mask_s']+row['bank_s']+row['workers_wall_s']+row['post_s']-row['data_to_far_s'])<1e-6
    return row
if __name__=='__main__':
    rows=[summarize(*args) for args in order()]
    write(V/'timings.csv',rows)
    result={}
    for label in ('150914','190412'):
        stats=result[label]={}
        for k in ('cpu','gpu','v2'):
            trials=[r for r in rows if r['hour']==label and r['kind']==k]
            assert [r['round'] for r in trials]==[1,2,3]
            stats[k]={f:distribution([r[f] for r in trials]) for f in
                  ('wall_s','filters_per_s','real_time','data_to_far_s','startup_exit_s','read_mask_s',
                   'bank_s','workers_wall_s','max_scan_s','post_s','max_warm_s','cpu_s')}
            t=stats[k]['wall_s']
            print(label,k,'wall',t,'post',round(stats[k]['post_s']['median'],4),
                  'max scan',round(stats[k]['max_scan_s']['median'],4))
        for k in ('gpu','cpu'):
            ratios=stats[k+'_over_v2']={}
            for key in ('wall_s','data_to_far_s','workers_wall_s','max_scan_s','post_s'):
                a,b=stats[k][key],stats['v2'][key]
                ratios[key]=dict(ratio_of_medians=a['median']/b['median'],
                                 by_round=[x/y for x,y in zip(a['values'],b['values'])])
            print(label,k,'speedup',ratios['wall_s'])
    result['conditions']={k:[min(row[k] for row in rows),max(row[k] for row in rows)]
          for k in ('min_free_GiB','min_mem_GiB','min_swap_free_MiB','load1_min','load1_max','max_vram_GiB',
                    'gpu_busy_min','gpu_busy_max','mean_busy_cpu_cores','other_busy_core_equivalent')}
    result['samples']=sum(r['samples'] for r in rows)
    save(V/'statistics.json',result)
