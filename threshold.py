"""Diagnose the L1 maximum found only in double precision, without changing cuts."""
import numpy as np,json
from pathlib import Path
from engines import engine,prepare_x,prepare_bank,weights,pycbc_cpu
from numeric import direct
from differences import table
def main():
    pycbc_cpu()
    k,tick=16,1283127
    meta=json.loads(Path('hour/metadata.json').read_text())
    t=16*((tick//1024-8)//16)
    local=tick-t*1024
    bank=np.load('hour/bank.npy',mmap_mode='r')[16:24]
    p=np.load('hour/L1_psd.npy')
    x=np.load('hour/L1_frames.npy',mmap_mode='r')[meta['valid'].index(t)]
    norm=weights(bank,p)
    a=dict(template=table('hour/bank.csv')[k],tick=tick,frame=t,gps=meta['origin']+tick/1024)
    for bits in (64,32):
        h=prepare_bank(bank,norm,bits)
        for kind in ('cpp','pycbc','direct'):
            if kind=='direct':
                z,_=direct(bank[0],x,p,bits)
            else:
                e=engine(kind,h,8)
                e.x[:]=prepare_x(x,p,bits)
                z=e.execute(0)[0]
            amp=abs(z)
            a[kind+str(bits)]=dict(snr=float(amp[local]),at_or_above=bool(amp[local]>=4),
                         adjacent=[float(amp[local-1]),float(amp[local+1])],
                         z=[float(z[local].real),float(z[local].imag)])
    print(json.dumps(a,indent=2))
if __name__=='__main__':main()
