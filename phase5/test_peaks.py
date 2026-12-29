"""Exercise the actual GPU paths for distance, masking, plateaus and threshold."""
import numpy as np
from scipy.signal import find_peaks
from device import Device
from engines import M,N,prepare_x
from compare import a,make_bands,triggers
from phase2_compare import measure
from phase2 import rows
from pathlib import Path
import json
from verify import ok

def test(k):
    b=5 if k==15 else 8
    bank=np.load('hour/bank.npy',mmap_mode='r')[:k]
    p=np.load('hour/L1_psd.npy')
    g=Device.from_bank(bank,p)
    x=np.zeros(M,np.complex128)
    z=np.zeros((k,N),np.complex128)
    z[0,[8192,24575]]=4
    z[1,[8190,8193,24570,24576]]=[7,6,6,7]
    z[2,[8220,8322,8424]]=[7,6,5]
    z[3,[10100,10203,10306]]=[5,6,7]
    z[4,8700:8704]=5
    z[4,9300:9305]=7
    z[5,[9020,9099]]=7
    z[6,[8999,9122,9240]]=[np.nextafter(4.,0.),4.,np.nextafter(4.,5.)]
    z[7,[0,N-1]]=50
    z[7,8200:8322]=4j
    z[8,8192:24576:103]=4
    # Many conflicting local peaks, more than one wave and many FFT batches.
    rng=np.random.default_rng(29122026)
    z[9,7950:24900:4]=rng.uniform(4,12,len(z[9,7950:24900:4]))
    z[10:]=rng.standard_normal(z[10:].shape)+1j*rng.standard_normal(z[10:].shape)
    hit,r=g.frame(x,3,synthetic=z)
    expected=[]
    for i,line in enumerate(z):
        peaks=find_peaks(abs(line),height=4,distance=102.4)[0]
        expected.extend((i,int(t)+3072) for t in peaks if 8192<=t<24576)
    assert list(zip(hit['k'],hit['t']))==expected
    assert np.count_nonzero(hit['k']==8)==160 and g.ties==1 and g.plateaus==3
    assert np.array_equal(r,hit['chi']>3)
    print('Synthetic',k,len(hit),'peaks',g.plateaus,'plateaus',g.ties,'conflict tie',flush=True)
    assert not len(g.frame(x,0)[0]) and not len(g.frame(x,0,False)[0])
    # Independently re-evaluate these real waveforms with phase 4 host routines.
    meta=json.loads(Path('hour/metadata.json').read_text())
    f=np.load('hour/L1_frames.npy',mmap_mode='r')
    bands=[make_bands(h,p) for h in bank]
    g.fft.q=np.empty_like(g.fft.z)
    for idx in (0,112,224):
        row=prepare_x(f[idx],p,64)
        start=meta['valid'][idx]
        check=np.empty_like(z)
        hit,r=g.frame(row,start,check=check)
        assert np.array_equal(r,hit['chi']>3)
        ref=[]
        for j in range(k//b):
            g.fft.ptr=g.fft.q.ctypes.data
            zref=g.fft.execute(j)
            assert np.array_equal(zref,check[j*b:j*b+b])
            for m,u in enumerate(zref):
                ref.append(triggers(u,g.fft.q[m,960:14401],bands[j*b+m],start))
        cmp=measure(hit,rows(ref,-1),True,64)
        ok(cmp)
        print('L1',k,idx,len(hit),{key:q['max_abs'] for key,q in cmp['fields'].items()},flush=True)
    g.close()
if __name__=='__main__':
    test(15)
    test(32)
