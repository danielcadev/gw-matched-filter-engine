"""New-event I/O and masks only. All processing primitives come from the locked engine."""
import os,sys,json,hashlib,time,subprocess,multiprocessing as mp
from pathlib import Path
from time import perf_counter as now
from summary import load,save
D=Path('phase5_5')
if __name__=='__main__' and len(sys.argv)==1:
    from admission import wait_for_memory
    from timing import monitor
    for kind in ('gpu','cpu'):
        out=D/kind
        if (out/'time.json').exists():continue
        wait_for_memory(3300)
        out.mkdir()
        samples=[monitor()]
        if kind=="gpu":assert samples[0]["mem_info_vram_total"]-samples[0]["mem_info_vram_used"]>2**31
        print(kind,samples[0]['utc'],'start',flush=True)
        t=now()
        run=subprocess.Popen(['taskset','-c','5,6',sys.executable,'-u',__file__,kind])
        while True:
            try:
                rc=run.wait(timeout=2)
                break
            except subprocess.TimeoutExpired:samples.append(monitor())
        wall=now()-t
        samples.append(monitor())
        assert rc==0,rc
        save(out/'time.json',dict(wall_s=wall,samples=samples))
        print(kind,wall,'seconds',flush=True)
    sys.exit(0)

import h5py,numpy as np
import scipy.signal  # load BLAS under the one-thread environment before audit imports
from compare import a,make_bands,triggers
from engines import prepare_bank,prepare_x,weights,engine,LO,HI
from device import Device
from coincidence import SINGLE,PAIR,candidates,cluster,write
from phase2 import rows
from prepare import digest,ranges
os.environ["OMP_NUM_THREADS"]=os.environ["OPENBLAS_NUM_THREADS"]="1"  # as in search5.py

EVENT0=1239080215
EARLY=1239076864
LATE=EARLY+4096
SHIFT=832  # closest multiple of 16 with end <= 1239083006
GPS=EVENT0-SHIFT
CENTER=2032+SHIFT

def read(d,part):
    p=D/(d+'-'+part+'.h5')
    gps=EARLY if part=='early' else LATE
    links=load(D/(d+'-links.json'))
    [url]=[k['url'] for k in links['strain'] if k['format']=='hdf5' and k['GPSstart']==gps
           and k['detector']==d and k['sampling_rate']==a.FS and k['duration']==4096]
    assert links['dataset']=='O3a_4KHZ_R1'
    with h5py.File(p,'r') as f:
        assert f['meta/Detector'][()].decode()==d and f['meta/GPSstart'][()]==gps
        assert f['meta/Duration'][()]==4096
        channel=f['meta/StrainChannel'][()].decode()
        assert channel==d+':DCS-CALIB_STRAIN_CLEAN_SUB60HZ_C01'
        y=f['strain/Strain']
        assert y.shape==(4096*a.FS,) and y.attrs['Xspacing']==1/a.FS and y.attrs['Xstart']==gps
        x=y[:]
        good=np.isfinite(x.reshape(-1,a.FS)).all(1)
        holes={'nonfinite':ranges(~good,gps)}
        for sub,title,labels in [('simple','DQ',['DATA','CBC_CAT1','CBC_CAT2']),
                                 ('injections','Inj',['NO_CBC_HW_INJ','NO_BURST_HW_INJ'])]:
            g=f['quality/'+sub]
            bits=g[title+'mask'][:]
            names=list(g[title+'Shortnames'][:].astype('U'))
            for label in labels:
                if label not in names:
                    holes[label]=None
                    continue
                eligible=(bits & (1<<names.index(label)))!=0
                good&=eligible
                holes[label]=ranges(~eligible,gps)
    return x,good,dict(gps=gps,url=url,channel=channel,sha256=digest(p),holes=holes)

def inputs():
    a.check_lock()
    data,meta={},{}
    for d in a.DETS:
        prev,q,r=read(d,'early')
        x,g,u=read(d,'late')
        assert r['gps']+4096==u['gps']==LATE
        cut=GPS+3616-LATE
        assert q[GPS-EARLY:].all() and g[:cut].all()
        if d=='H1':assert not g[cut:cut+16].all()
        y=np.concatenate((prev[(GPS-EARLY)*a.FS:],x[:cut*a.FS]))
        assert len(y)==3616*a.FS and np.isfinite(y).all()
        data[d]=y
        meta[d]=dict(early=r,late=u,unused_intervals_in_selection=[],
                     strain_sha256=hashlib.sha256(y).hexdigest(),samples=len(y))
        del prev,x
    starts=list(range(0,3600,16))
    noise=[t for t in starts if t+32<=2024+SHIFT or t>=2072+SHIFT]
    assert len(starts)==225 and len(noise)==220 and CENTER in starts and CENTER not in noise
    info=dict(inputs=meta,fs=a.FS,read_gps=[GPS,GPS+3616],central_gps=[GPS+8,GPS+3608],
              frame_gps=[GPS+CENTER,GPS+CENTER+32],first_in_event_file=-SHIFT,
              frames=len(starts),background_frames=len(noise),background_seconds=len(noise)*16,
              omitted_from_background_gps=ranges(mask(starts)&~mask(noise),GPS))
    return data,starts,noise,info

def scan(d,core,kind,x,starts,noise,bank,out):
    os.sched_setaffinity(0,{core})
    t0=now()
    spec,psd=a.prepare(x,starts,noise)
    data=prepare_x(np.stack([spec[t] for t in starts]),psd,64)
    h=prepare_bank(bank,weights(bank,psd),64)
    bands=[make_bands(v,psd) for v in bank]
    hashes=[hashlib.sha256(q).hexdigest() for q in (psd,h,data)]
    gpu=kind=='gpu'
    e=Device(h,8,bands) if gpu else engine('cpp',h,8)
    ready=now()
    if gpu:e.warm(data)
    else:
        for line in data[:2]:
            e.x[:]=line
            for i in range(125):e.execute(i)[:,16384].sum()
    warm=now()
    with (out/(d+'.bin')).open('wb') as f,(out/(d+'.reject')).open('wb') as flags:
        for j,(t,line) in enumerate(zip(starts,data)):
            if gpu:
                hits,bad=e.frame(line,t)
            else:
                e.x[:]=line
                group=[]
                for i in range(125):
                    for m,z in enumerate(e.execute(i)):
                        group.append(triggers(z,e.q[m,LO:HI],bands[i*8+m],t))
                hits=rows(group,-1)
                bad=(hits['chi']>3).astype('u1')
            hits.tofile(f)
            bad.tofile(flags)
            if (j+1)%75==0:print(kind,d,j+1,'frames',flush=True)
    if gpu:e.close()
    save(out/(d+'.json'),dict(sha256=hashes,prep_s=ready-t0,warm_s=warm-ready,
         scan_s=now()-warm,ties=getattr(e,'ties',None),plateaus=getattr(e,'plateaus',None)))

def mask(starts):
    live=np.zeros(4096,bool)
    for t in starts:live[t+8:t+24]=True
    return live

def pairs(out,starts,noise):
    full=mask(starts)
    blind=mask(noise)
    def stream(d):
        x=np.memmap(out/(d+'.bin'),dtype=SINGLE,mode='r')
        i=x['k'].argsort(kind='stable')
        bad=np.fromfile(out/(d+'.reject'),dtype='u1')
        assert len(bad)==len(x)
        return x[i],bad[i]
    (h,hr),(l,lr)=map(stream,a.DETS)
    hw,lw=[dict(t=r['t'],k=r['k'],snr=r['rw']) for r in (h,l)]
    c=candidates(h,l,full)
    slides=[]
    with (out/'raw.bin').open('wb') as raw,(out/'veto.bin').open('wb') as veto:
        for s in a.SHIFTS:
            lo,hi=np.searchsorted(c[:,0],[s,s+1])
            r=c[lo:hi]
            if s:
                u=h['t'][r[:,1]]//1024
                v=l['t'][r[:,2]]//1024
                r=r[blind[u]&blind[v]&blind[u-s]&blind[v+s]]
            accepted=(hr[r[:,1]]|lr[r[:,2]])==0
            p=cluster(h,l,r,s,False)
            q=cluster(hw,lw,r[accepted],s,False)
            p.tofile(raw)
            q.tofile(veto)
            slides.append(dict(shift_s=s,seconds=a.exposure(blind,s) if s else int(full.sum()),raw=len(p),veto=len(q)))
    write(out/'slides.csv',slides)
    seconds=sum(v['seconds'] for v in slides if v['shift_s'])
    assert seconds==1342120
    for mode in ('raw','veto'):
        r=np.memmap(out/(mode+'.bin'),mode='r',dtype=PAIR)
        bg=np.sort(r['rank'][r['s']!=0])
        fg=[]
        for _,k,u,v,score in r[r['s']==0]:
            tail,far=a.far(bg,score,seconds)
            fg.append(dict(k=k,h=u,l=v,rank=score,tail=tail,far_day=far))
        write(out/(mode+'.csv'),fg)

if __name__=='__main__':
    assert __debug__
    a.check_lock()
    kind=sys.argv[1]
    assert kind in ('cpu','gpu')
    out=D/kind
    assert os.sched_getaffinity(0)=={5,6} and os.environ["OMP_NUM_THREADS"]==os.environ["OPENBLAS_NUM_THREADS"]=="1"
    x,starts,noise,info=inputs()
    assert info==load(D/'data.json')
    bank=np.load('hour/bank.npy',mmap_mode='r')
    assert bank.shape==(1000,len(a.K))
    ctx=mp.get_context('fork')
    procs=[ctx.Process(target=scan,args=(d,core,kind,x[d],starts,noise,bank,out)) for d,core in zip(a.DETS,(5,6))]
    for p in procs:p.start()
    for p in procs:p.join()
    assert all(p.exitcode==0 for p in procs)
    del x,bank
    pairs(out,starts,noise)
