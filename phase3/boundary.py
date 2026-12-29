"""Post-hoc diagnosis of two threshold crossings, without changing decisions."""
import json
from pathlib import Path
import numpy as np
from gpu import GPU,P
from engines import weights,prepare_bank,prepare_x,engine
from differences import table
from phase2 import SINGLE
meta=json.loads(Path('hour/metadata.json').read_text())
psd=np.load('hour/L1_psd.npy')
bank=np.load('hour/bank.npy',mmap_mode='r')
data=np.load('hour/L1_frames.npy',mmap_mode='r')
out=[]
for k,tick in [(16,1283127),(143,3098528)]:
    frame=16*((tick//1024-8)//16)
    local=tick-frame*1024
    x=data[meta['valid'].index(frame)]
    b=bank[k//8*8:k//8*8+8]
    row=dict(param=table('hour/bank.csv')[k],tick=tick,frame=frame,gps=meta['origin']+tick/1024)
    for bits in (64,32):
        h=prepare_bank(b,weights(b,psd),bits)
        spec=prepare_x(x,psd,bits)
        for kind in ('cpp','gpu'):
            if kind=='cpp':
                e=engine('cpp',h,8)
                e.x[:]=spec
            else:
                e=GPU(h,8,save=True)
                e.upload(spec)
            z=e.execute(0)[k%8]
            amp=abs(z)
            path=Path('phase2') if kind=='cpp' else P/'large'
            def stream(d):return np.memmap(path/f'{kind}{bits}_{d}.bin',mode='r',dtype=SINGLE)
            l=stream('L1')
            found=l[(l['trial']==-1)&(l['k']==k)&(l['t']==tick)]
            assert len(found)==int(amp[local]>=4)
            if len(found):assert float(amp[local])==found['snr'][0]
            hh=stream('H1')
            dt=hh['t'][(hh['trial']==-1)&(hh['k']==k)].astype('i8')-tick
            shifts=np.rint(dt/1024).astype('i8')
            possible=shifts[(abs(shifts)<=200)&(abs(dt-shifts*1024)<=12)]
            row[kind+str(bits)]=dict(snr=float(amp[local]),pass_snr=bool(len(found)),neighbors=[float(amp[local-1]),float(amp[local+1])],
                        candidate_shifts=possible.tolist())
            if kind=='gpu':e.close()
    out.append(row)
print(json.dumps(out,indent=2))
