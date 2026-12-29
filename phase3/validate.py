"""Use original analysis entry points with GPU filters; write only below phase3/."""
import os,sys,hashlib,json
from pathlib import Path
import numpy as np
from compare import a,make_bands,triggers
from engines import weights,prepare_bank,prepare_x,engine,LO,HI,N
from gpu import GPU,P
from numeric import Stats
import phase1,phase2
NAMES=('gpu64','gpu32')
SMALL=P/'small'
LARGE=P/'large'

class GPUValidator:
    def __init__(self,bank,psd,stats,tag):
        self.psd=psd
        self.stats=stats
        self.tag=tag
        self.norm=weights(bank,psd)
        self.bands=[make_bands(h,psd) for h in bank]
        self.k=len(bank)
        self.b=5 if self.k==15 else 8
        self.gpu={}
        self.cpu={}
        for bits in (64,32):
            h=prepare_bank(bank,self.norm,bits)
            self.gpu[bits]=GPU(h,self.b,save=True)
            self.cpu[bits]=engine('cpp',h,self.b)
    def run(self,x,t,label,check=True,full_direct=False,scan=True):
        groups={n:[] for n in NAMES}
        for bits in (64,32):
            row=prepare_x(x,self.psd,bits)
            self.gpu[bits].upload(row)
            if check:
                self.cpu[bits].x[:]=row
                self.gpu[bits].compact()
        for j in range(self.k//self.b):
            k=j*self.b
            z={bits:g.execute(j) for bits,g in self.gpu.items()}
            if check:
                loc=[self.tag,label,t,k]
                ref={bits:c.execute(j) for bits,c in self.cpu.items()}
                for bits,g in self.gpu.items():
                    self.stats.add(f'gpu{bits}_vs_cpp{bits}',z[bits],ref[bits],bits,loc)
                    assert np.array_equal(g.centers[k:k+self.b],z[bits][:,N//2])
                    assert not g.q[:,:LO].any() and not g.q[:,HI:].any()
                self.stats.add('gpu32_vs_cpp64',z[32],ref[64],32,loc)
                self.stats.add('gpu32_vs_gpu64',z[32],z[64],32,loc)
            if scan:
                for bits,g in self.gpu.items():
                    dest=groups[f'gpu{bits}']
                    for m,row in enumerate(z[bits]):
                        dest.append(triggers(row,g.q[m,LO:HI],self.bands[k+m],t))
        return groups

def small():
    # Use the original draw order and injection generator in audit.main.
    results={}
    stats=Stats()
    class Current:
        def __init__(self,bank,psd):
            self.id=phase1.key(psd)
            self.v=GPUValidator(bank,psd,stats,self.id.hex()[:12])
            self.norm=self.v.norm
        def triggers(self,x,t):
            key=self.id,t,phase1.key(x)
            assert key not in results
            streams=self.v.run(x,t,len(results))
            results[key]=streams['gpu32']
            return streams['gpu64']
    class Saved:
        def __init__(self,bank,psd):
            self.id=phase1.key(psd)
            self.norm=weights(bank,psd)
        def triggers(self,x,t):return results.pop((self.id,t,phase1.key(x)))
    for name,cls in zip(NAMES,(Current,Saved)):
        a.OUT=SMALL/name
        a.Filter=cls
        print(name,flush=True)
        a.main()
        phase1.efficiency()
        stats.save(SMALL/'numeric.json')
    assert not results
    for r in stats.data.values():assert r['n']==1472*15*N
    print('Small stats',stats.data)

def large(d):
    # Use phase 2's exact data mask, preparation, off-grid draws and binary layout.
    phase2.Validator=GPUValidator
    phase2.NAMES=NAMES
    phase2.D=LARGE
    phase2.scan(d)

if __name__=='__main__':
    if sys.argv[1]=='small':small()
    elif sys.argv[1] in a.DETS:large(sys.argv[1])
    else:raise ValueError('small, H1 or L1 required')
