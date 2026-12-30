"""Load continuous O4a samples only. Computational paths are the sealed v2 engine."""
from time import perf_counter as now
started=now()
import hashlib,multiprocessing as mp,os,sys
from pathlib import Path
import h5py,numpy as np
import scipy.signal
from selection import W,M,DETS,FLAGS,read,save,digest
import hour55 as ref
from search6 import hybrid_scan
from test_pairs import native
from compare import a

V=Path('phase6_v2')
FS=4096
STARTS=list(range(0,3600,16))
NOISE=[t for j,t in enumerate(STARTS) if not 110<=j<115]
assert len(STARTS)==225 and len(NOISE)==220
def sha(x):
    return hashlib.sha256(x).hexdigest()

def series(d,t,files):
    """Assemble only adjacent verified seconds. Gaps, duplicates and nonfinite values fail."""
    cursor=t
    chunks,parts=[],[]
    for record in files:
        gps=record['gps']
        lo,hi=max(gps,t),min(gps+4096,t+3616)
        if record['detector']!=d or hi<=lo:continue
        assert lo==cursor and record['file']==Path(record['file']).name
        path=W/'raw'/record['file']
        assert path.stat().st_size==record['bytes']
        with h5py.File(path,'r') as f:
            assert f['meta/Detector'][()].decode()==d and f['meta/GPSstart'][()]==gps
            assert f['meta/Duration'][()]==4096
            channel=f['meta/StrainChannel'][()].decode()
            assert channel==d+':GDS-CALIB_STRAIN_CLEAN_AR'
            z=f['strain/Strain']
            assert z.shape==(4096*FS,) and z.attrs['Xstart']==gps and z.attrs['Xspacing']==1/FS
            for group,kind,flags in (('simple','DQ',FLAGS[:3]),('injections','Inj',FLAGS[3:])):
                g=f['quality/'+group]
                labels=list(g[kind+'Shortnames'][:].astype('U'))
                values=g[kind+'mask'][lo-gps:hi-gps]
                assert len(values)==hi-lo
                for flag in flags:
                    bad=np.flatnonzero((values&(1<<labels.index(flag)))==0)
                    if len(bad):raise ValueError((d,flag,lo+int(bad[0])))
            y=z[(lo-gps)*FS:(hi-gps)*FS]
            assert len(y)==(hi-lo)*FS and np.isfinite(y).all()
            chunks.append(y)
            parts.append(dict(file=path.name,start_gps=lo,end_gps=hi,sha256=record['sha256']))
        cursor=hi
    assert cursor==t+3616
    x=np.concatenate(chunks) if len(chunks)>1 else chunks[0]
    assert x.size==3616*FS and x.dtype==np.float64
    return x,dict(parts=parts,channel=channel,sha256=sha(x),samples=len(x),verified_s=3616,
                  gaps_s=0,invalid_s=0,head16=sha(x[:16*FS]),tail16=sha(x[-16*FS:]))

def inputs(i):
    h=read(M/'hours.json')[i]
    files=read(M/'downloads.json')
    assert len(files)==50 and h['id']==i
    x,proof={},{}
    for d in DETS:x[d],proof[d]=series(d,h['read_gps'],files)
    return x,dict(**h,detectors=proof)
def main(i):
    assert __debug__ and os.sched_getaffinity(0)=={5,6}
    assert os.getenv('OMP_NUM_THREADS')==os.getenv('OPENBLAS_NUM_THREADS')=='1'
    a.check_lock()
    out=W/'runs'/f'{i:02d}'
    start=now()
    x,proof=inputs(i)
    save(out/'inputs.json',proof)
    bank=np.load('hour/bank.npy',mmap_mode='r')
    assert bank.shape==(1000,len(a.K))
    config=read(V/'config.json')
    ready=now()
    ctx=mp.get_context('fork')
    procs=[ctx.Process(target=hybrid_scan,args=(d,c,'v2',x[d],STARTS,NOISE,bank,out,STARTS,config))
           for d,c in zip(DETS,(5,6))]
    for p in procs:p.start()
    for p in procs:p.join()
    assert all(p.exitcode==0 for p in procs),[p.exitcode for p in procs]
    del x,bank
    workers=now()
    np.stack([ref.mask(STARTS),ref.mask(NOISE)]).tofile(out/'mask.bin')
    result=native(out,out,2)
    assert result['live_s']==3600 and result['slide_s']==1342120 and result['threads']==2
    end=now()
    save(out/'stages.json',dict(id=i,import_s=start-started,read_s=ready-start,workers_s=workers-ready,
        post_s=end-workers,data_to_far_s=end-start,native=result))
if __name__=='__main__':main(int(sys.argv[1]))
