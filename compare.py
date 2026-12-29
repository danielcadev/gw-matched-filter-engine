"""Exercise both FFT libraries and precisions on identical spectra, keeping full phase."""
import numpy as np
import os
import audit as a
os.environ["OPENBLAS_NUM_THREADS"]=os.environ["OMP_NUM_THREADS"]="1"
from engines import weights,prepare_bank,prepare_x,engine,LO,HI,N
from numeric import norm_check,Stats,direct,pycbc_cpu
from scipy import fft,signal

NAMES=('pycbc64','cpp64','pycbc32','cpp32')
carrier=a.ROOTS[(LO*np.arange(N))%N]
def triggers(z,product,bands,start):
    # Same cuts as audit.Filter, with the carrier present in every band.
    amp=abs(z)
    peaks=signal.find_peaks(amp,height=4,distance=.10*a.RATE)[0]
    cuts,w=bands
    out=[]
    for i in peaks[(peaks>=8*a.RATE)&(peaks<24*a.RATE)]:
        partial=np.add.reduceat(product*a.ROOTS[(a.K*i)%N],cuts)
        c=float(np.sum(abs(partial-w*z[i])**2/w)/14)
        rho=float(amp[i])
        rw=rho*((1+c**3)/2)**(-1/6) if c>1 else rho
        out.append(a.Trigger(int(i)+start*a.RATE,rho,c,rw))
    return out

def make_bands(h,psd):
    p=4*a.DF*abs(h)**2/psd
    cum=np.cumsum(p)/p.sum()
    cuts=np.r_[0,1+np.searchsorted(cum,np.arange(1,8)/8)]
    w=np.add.reduceat(p,cuts)/p.sum()
    assert np.all(w>0)
    return cuts,w

class Validator:
    def __init__(self,bank,psd,stats,tag):
        pycbc_cpu()
        self.bank=bank
        self.psd=psd
        self.stats=stats
        self.tag=tag
        self.norm=weights(bank,psd)
        norm_check(bank,psd,self.norm,stats,tag)
        self.bands=[make_bands(h,psd) for h in bank]
        self.b=5 if len(bank)==15 else 8
        self.engines={}
        for bits in (64,32):
            h=prepare_bank(bank,self.norm,bits)
            for kind in ('pycbc','cpp'):
                self.engines[kind+str(bits)]=engine(kind,h,self.b)
    def run(self,x,t,label,check=True,full_direct=False,scan=True):
        streams={name:[] for name in NAMES}
        for bits in (64,32):
            data=prepare_x(x,self.psd,bits)
            for kind in ('pycbc','cpp'):
                self.engines[kind+str(bits)].x[:]=data
        for k in range(0,len(self.bank),self.b):
            z={name:e.execute(k//self.b) for name,e in self.engines.items()}
            where=[self.tag,label,t,k]
            if check:
                for name in NAMES[1:]:
                    self.stats.add(name+'_vs_pycbc64',z[name],z['pycbc64'],int(name[-2:]),where)
                self.stats.add('cpp32_vs_pycbc32',z['cpp32'],z['pycbc32'],32,where)
                if len(self.bank)==15:
                    kernel=4*a.DF*self.bank[k:k+self.b].conj()/(self.psd*self.norm[k:k+self.b,None])
                    orig=fft.ifft(kernel*x,n=N,axis=1,norm='forward')*carrier
                    self.stats.add('audit_vs_pycbc64',orig,z['pycbc64'],64,where)
                for j in range(self.b):
                    if full_direct or k+j in (1,len(self.bank)//2,len(self.bank)-1):
                        for bits in (64,32):
                            ref,_=direct(self.bank[k+j],x,self.psd,bits)
                            self.stats.add(f'pycbc{bits}_vs_core{bits}',z['pycbc'+str(bits)][j],ref,bits,where+[j])
                            if bits==64:
                                self.stats.add('cpp64_vs_core64',z['cpp64'][j],ref,64,where+[j])
                                self.stats.add('cpp32_vs_core64',z['cpp32'][j],ref,32,where+[j])
            if scan:
                for name,e in self.engines.items():
                    for j,row in enumerate(z[name]):
                        streams[name].append(triggers(row,e.q[j,LO:HI],self.bands[k+j],t))
        return streams
