"""Select windows using only published segment lists and event metadata."""
import csv,hashlib,json
from pathlib import Path
W=Path('o4a_sweep')
M=W/'metadata'
DETS=('H1','L1')
FLAGS=('DATA','CBC_CAT1','CBC_CAT2','NO_CBC_HW_INJ','NO_BURST_HW_INJ')
START,END=1368975618,1389456018
DATASET='O4a_4KHZ_R1'

def read(path):
    return json.loads(Path(path).read_text())
def save(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def joint():
    intervals=[(START,END)]
    for d in DETS:
        for flag in FLAGS:
            name=d+'_'+flag
            x=read(M/(name+'.json'))
            assert (x['dataset'],x['id'],x['start'],x['end'])==(DATASET,name,START,END)
            intervals=[(max(a,c),min(b,e)) for a,b in intervals for c,e in x['segments'] if min(b,e)>max(a,c)]
    assert all(a<b<=c<e for (a,b),(c,e) in zip(intervals,intervals[1:]))
    return intervals

def choose():
    intervals=joint()
    catalog=list(read(M/'catalog.json')['events'].values())
    assert len(catalog)==129 and all(e['catalog.shortName']=='GWTC-4.0' for e in catalog)
    with open('hour/bank.csv') as f:bank=[(float(v['m1']),float(v['m2'])) for v in csv.DictReader(f)]
    masses=[(a*b)**.6/(a+b)**.2 for a,b in bank]
    choices=[]
    for e in catalog:
        if not e['chirp_mass_source'] or e['redshift'] is None:continue
        mc=e['chirp_mass_source']*(1+e['redshift'])
        if not min(masses)<=mc<=max(masses) or (e['p_astro'] or 0)<.99 or (e['network_matched_filter_snr'] or 0)<12:continue
        start=int(e['GPS'])-1808
        if sum(start<=v['GPS']<start+3616 for v in catalog)!=1:continue
        for a,b in intervals:
            if a<=start and start+3616<=b:
                choices.append((e['network_matched_filter_snr'],start,a,b,e['commonName']))
    choices.sort(reverse=True)
    blocks=[(z[1],1) for z in choices[:2]]
    long=[]
    for _,t,a,b,name in choices[2:]:
        for j in range(22):
            u=t-3600*j
            v=u+22*3600+16
            if a<=u and v<=b and sum(u<=z['GPS']<v for z in catalog)==1:
                long.append((min(u-a,b-v),u))
    blocks.append((max(long)[1],22))
    starts=sorted(t+3600*i for t,n in blocks for i in range(n))
    assert len(starts)==24 and all(u+3600<=v for u,v in zip(starts,starts[1:]))
    hours=[dict(id=i,read_gps=t,start_gps=t+8,end_gps=t+3608) for i,t in enumerate(starts)]
    events=[e for e in catalog if any(u+8<=e['GPS']<u+3608 for u in starts)]
    assert len(events)==3
    ranges=[[u+8,u+3600*n+8] for u,n in sorted(blocks)]
    stats=dict(dataset=DATASET,period=[START,END],segments=len(intervals),eligible_s=sum(b-a for a,b in intervals),
               longest_s=max(b-a for a,b in intervals),eligible_24h_segments=sum(b-a>=86416 for a,b in intervals),
               bank_chirp_range=[min(masses),max(masses)],catalog_events=len(catalog),coverage=ranges,
               controls=[dict(name=e['commonName'],gps=e['GPS'],snr=e['network_matched_filter_snr'],
                  approx_mc_detector=e['chirp_mass_source']*(1+e['redshift'])) for e in events])
    save(M/'availability.json',stats)
    save(M/'hours.json',hours)
    with (M/'clean.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['start_gps','end_gps','duration_s'])
        w.writerows((a,b,b-a) for a,b in intervals)
    files={}
    for line in (M/'strain-md5.txt').read_text().splitlines():
        md5,path=line.split()
        d,folder,fn=path.split('/')
        gps=int(fn.split('-')[-2])
        if d not in DETS or not any(gps<u+3616 and gps+4096>u for u in starts):continue
        assert fn==f'{d[0]}-{d}_GWOSC_{DATASET}-{gps}-4096.hdf5' and folder.isdigit()
        files[gps,d]=dict(detector=d,gps=gps,md5=md5,file=fn,url=f'https://gwosc.org/archive/data/{DATASET}/{folder}/{fn}')
    for t in starts:
        for d in DETS:
            assert all((g,d) in files for g in range(t//4096*4096,t+3616,4096))
    save(M/'files.json',[files[k] for k in sorted(files)])
    print(stats,len(files),'files',flush=True)
if __name__=='__main__':choose()
