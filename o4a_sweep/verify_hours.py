"""For each unassociated passing candidate, recompute the complete hour and its background."""
import os,multiprocessing as mp,shutil,time
import numpy as np
import scipy.signal
from selection import W,DETS,read,save
from search import inputs,STARTS,NOISE,ref,a,sha
from review import stream
from engines import prepare_bank,prepare_x,weights,engine,LO,HI
from phase2 import rows
from compare import triggers,make_bands
from test_pairs import compare
from phase2_compare import measure
from check5 import ok
from admission import wait_for_memory

def scan(d,c,x,bank,out,run):
    os.sched_setaffinity(0,{c})
    spec,p=a.prepare(x,STARTS,NOISE)
    h=prepare_bank(bank,weights(bank,p),64)
    data=prepare_x(np.stack([spec[t] for t in STARTS]),p,64)
    assert [sha(v) for v in (p,h,data)]==read(run/(d+'.json'))['sha256']
    bands=[make_bands(row,p) for row in bank]
    e=engine('pycbc',h,8)
    with (out/(d+'.bin')).open('wb') as f,(out/(d+'.reject')).open('wb') as vf:
        for j,t in enumerate(STARTS):
            e.x[:]=data[j]
            group=[]
            for b in range(125):
                for m,z in enumerate(e.execute(b)):group.append(triggers(z,e.q[m,LO:HI],bands[8*b+m],t))
            hit=rows(group,-1)
            hit.tofile(f)
            (hit['chi']>3).astype('u1').tofile(vf)
            if (j+1)%75==0:print(out.name,d,j+1,'PyCBC frames',flush=True)
def one(i):
    wait_for_memory(3900)
    run=W/'runs'/f'{i:02d}'
    out=W/'pycbc'/run.name
    if (out/'checks.json').is_file():return read(out/'checks.json')
    assert shutil.disk_usage('.').free>205*2**30
    out.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    x,proof=inputs(i)
    assert proof==read(run/'inputs.json')
    bank=np.load('hour/bank.npy',mmap_mode='r')
    ctx=mp.get_context('fork')
    procs=[ctx.Process(target=scan,args=(d,c,x[d],bank,out,run)) for d,c in zip(DETS,(5,6))]
    for p in procs:p.start()
    for p in procs:p.join()
    assert all(p.exitcode==0 for p in procs)
    del x,bank
    ref.pairs(out,STARTS,NOISE)
    checks=compare(run,out)
    for d in DETS:
        q=checks[d]=measure(stream(run,d),stream(out,d),True,64)
        ok(q)
        assert (out/(d+'.reject')).read_bytes()==(run/(d+'.reject')).read_bytes()
    checks['elapsed_s']=time.perf_counter()-start
    save(out/'checks.json',checks)
    print(run.name,'PyCBC full hour, flags, slides, pair identities, order, tails and FAR agree',flush=True)
    return checks
if __name__=='__main__':
    assert __debug__
    ids=sorted({r['id'] for r in read(W/'review.json') if not r['control'] and r['passes_far'] and r['passes_chi']})
    print('Unassociated passing hours',ids,flush=True)
    save(W/'pycbc-hours.json',{i:one(i) for i in ids})
