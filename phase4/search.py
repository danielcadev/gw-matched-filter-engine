"""FP64 GWOSC-to-FAR search, one invocation per independent measurement."""
import time
now=time.perf_counter
started=now()
import csv,hashlib,json,math,multiprocessing as mp,os,resource,sys
from pathlib import Path
import numpy as np
from scipy import signal
from compare import a,make_bands
from prepare import read
from engines import engine,weights,prepare_bank,prepare_x,LO,HI
from gpu import GPU
from phase2 import SINGLE
from coincidence import candidates,cluster,write,PAIR
os.environ['OMP_NUM_THREADS']=os.environ['OPENBLAS_NUM_THREADS']='1'
def digest(x):
    return hashlib.sha256(x).hexdigest()
def save(path,record):
    path.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
def load(path):
    return Path(path).read_text()
def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024

def detector(det,core,kind,x,valid,blind,bank,out):
    os.sched_setaffinity(0,{core})
    start=now()
    p0=time.process_time()
    size=len(bank)
    batch=5 if size==15 else 8
    frames,psd=a.prepare(x,valid,blind)
    spec=np.stack([frames[t] for t in valid])
    del frames
    cond=now()
    bands=[make_bands(h,psd) for h in bank]
    h=prepare_bank(bank,weights(bank,psd),64)
    data=prepare_x(spec,psd,64)
    del spec
    hashes=[digest(h),digest(data)]
    assert hashes==json.loads(load(f'phase3/bench/{size}-64-full-1.json'))['workers'][det]['sha256']
    prep=now()
    gpu=kind=='gpu'
    e=GPU(h,batch,save=True) if gpu else engine('cpp',h,batch)
    def upload(row):
        if gpu:e.upload(row)
        else:e.x[:]=row
    ready=now()
    total=0j
    for row in data[:2]:
        upload(row)
        for i in range(size//batch):
            total+=complex(e.execute(i)[:,16384].sum(dtype=np.complex128))
    warm=now()
    affinity=[os.sched_getaffinity(int(tid)) for tid in os.listdir('/proc/self/task') if os.path.exists('/proc/self/task/'+tid)]
    filtered=peaks_s=chi_s=written=0.
    count=reject=0
    # Original compare.triggers split at the same central-peak cut for timing.
    with (out/f'{det}.bin').open('wb') as f:
        for idx,t in enumerate(valid):
            t0=now()
            upload(data[idx])
            filtered+=now()-t0
            rows=[]
            for k in range(0,size,batch):
                t0=now()
                z=e.execute(k//batch)
                filtered+=now()-t0
                if t not in blind:continue
                for j,row in enumerate(z):
                    t0=now()
                    amp=abs(row)
                    peaks=signal.find_peaks(amp,height=4,distance=.10*a.RATE)[0]
                    center=peaks[(peaks>=8*a.RATE)&(peaks<24*a.RATE)]
                    t1=now()
                    peaks_s+=t1-t0
                    cuts,w=bands[k+j]
                    product=e.q[j,LO:HI]
                    for i in center:
                        partial=np.add.reduceat(product*a.ROOTS[(a.K*i)%a.N],cuts)
                        c=float(np.sum(abs(partial-w*row[i])**2/w)/14)
                        rho=float(amp[i])
                        rw=rho*((1+c**3)/2)**(-1/6) if c>1 else rho
                        reject+=int(c>3)
                        rows.append((-1,k+j,int(i)+t*a.RATE,rho,c,rw))
                    chi_s+=now()-t1
            t0=now()
            count+=len(rows)
            if rows: np.array(rows,dtype=SINGLE).tofile(f)
            written+=now()-t0
            if idx%50==0:
                print(det,idx,'of',len(valid),'elapsed',round(now()-start,2),'singles',count,flush=True)
    done=now()
    if gpu:e.close()
    end=now()
    result=dict(det=det,start=start,end=end,cpu=core,affinity=[sorted(v) for v in affinity],batch=batch,
        checksum=[total.real,total.imag],sha256=hashes,psd_sha256=digest(psd),singles=count,rejected=reject,
        frames=len(valid),blind_frames=len(blind),filters=len(valid)*size,peak_MiB=rss(),
        total_s=end-start,cpu_s=time.process_time()-p0,conditioning_s=cond-start,
        weight_bands_hash_s=prep-cond,plan_upload_s=ready-prep,warmup_s=warm-ready,
        scan_s=done-warm,filter_transfer_s=filtered,peaks_s=peaks_s,chi_reweight_s=chi_s,
        write_s=written,scan_misc_s=done-warm-filtered-peaks_s-chi_s-written,
        close_s=end-done,vram_bytes=getattr(e,'vram',0))
    save(out/f'{det}.json',result)

def pair_and_far(out,live):
    start=now()
    def singles(d):
        r=np.memmap(out/f'{d}.bin',dtype=SINGLE,mode='r')
        return r[r['k'].argsort(kind='stable')]
    h,l=singles('H1'),singles('L1')
    cand=candidates(h,l,live)
    t1=now()
    modes=('raw','veto')
    slides=[]
    with (out/'raw.bin').open('wb') as raw,(out/'veto.bin').open('wb') as veto:
        for s in a.SHIFTS:
            lo,hi=np.searchsorted(cand[:,0],[s,s+1])
            rec=dict(shift_s=s,seconds=a.exposure(live,s))
            for mode,f in zip(modes,(raw,veto)):
                pairs=cluster(h,l,cand[lo:hi],s,mode=='veto')
                pairs.tofile(f)
                rec[mode]=len(pairs)
            slides.append(rec)
    write(out/'slides.csv',slides)
    t2=now()
    seconds=sum(r['seconds'] for r in slides if r['shift_s'])
    summary=dict(candidates=len(cand),slide_s=seconds,live_s=int(live.sum()),far_floor=86400/seconds)
    for mode in modes:
        r=np.memmap(out/f'{mode}.bin',mode='r',dtype=PAIR)
        bg=np.sort(r['rank'][r['s']!=0])
        fg=[]
        for _,k,u,v,rank in r[r['s']==0]:
            tail,far=a.far(bg,rank,seconds)
            fg.append(dict(k=k,h=u,l=v,lag_ms=(int(u)-int(v))*1000/1024,rank=rank,tail=tail,far_day=far))
        if fg:write(out/f'{mode}_foreground.csv',fg)
        summary[mode]=dict(background=len(bg),foreground=len(fg),passing=sum(r['far_day']<=1 for r in fg),
            min_far=fg[0]['far_day'] if fg else None,max_score=float(fg[0]['rank']) if fg else None)
    save(out/'result.json',summary)
    end=now()
    return dict(pairing_s=t1-start,cluster_veto_s=t2-t1,far_output_s=end-t2,done=end)

def main(kind,k,out):
    assert kind in ('gpu','cpu') and k in (15,1000)
    a.check_lock()
    before=now()
    meta=json.loads(load('hour/metadata.json'))
    data={d:read(d) for d in a.DETS}
    for d in a.DETS:
        assert data[d][2]['sha256']==meta['inputs'][d]['sha256']
    good=data['H1'][1]&data['L1'][1]
    valid=[t for t in range(240,3825,16) if good[t:t+32].all()]
    blind=[t for t in valid if t+32<=1792+232 or t>=1792+280]
    assert valid==meta['valid'] and blind==meta['blind']
    live=np.zeros(4096,bool)
    for t in blind:live[t+8:t+24]=True
    assert live.sum()==3520
    read_end=now()
    bank=np.empty((k,len(a.K)),complex)
    with open('hour/bank.csv') as f:
        for i,r in zip(range(k),csv.DictReader(f)):
            assert int(r['id'])==i
            bank[i]=a.waveform(*[float(r[q]) for q in ('m1','m2','spin')])
            assert digest(bank[i])==r['sha256_c128']
    generated=now()
    # Read-only parent arrays shared on Linux. HIP initialization is child-only.
    ctx=mp.get_context('fork')
    procs=[ctx.Process(target=detector,args=(d,core,kind,data[d][0],valid,blind,bank,out))
           for d,core in zip(a.DETS,(5,6))]
    for p in procs:p.start()
    for p in procs:p.join()
    assert all(p.exitcode==0 for p in procs),[p.exitcode for p in procs]
    del data,bank
    workers_done=now()
    pair=pair_and_far(out,live)
    end=pair.pop('done')
    save(out/'stages.json',dict(kind=kind,k=k,start=started,read_start=before,done=end,
        import_lock_s=before-started,read_mask_s=read_end-before,bank_s=generated-read_end,
        workers_wall_s=workers_done-generated,post_s=end-workers_done,data_to_far_s=end-before,
        parent_cpu_s=time.process_time(),parent_peak_MiB=rss(),**pair))
    print('FAR complete',kind,k,end-before,flush=True)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]),Path(sys.argv[3]))
