"""Check adjacent maxima for template 998 in the last off-grid trial."""
import json
from pathlib import Path
import numpy as np
from engines import weights,prepare_bank,prepare_x,engine,LO,HI
from gpu import GPU,P
from compare import a,triggers,make_bands
from differences import table
from phase2 import SINGLE
meta=json.loads(Path('hour/metadata.json').read_text())
trial=json.loads(Path('hour/trials.json').read_text())[83]
psd=np.load('hour/L1_psd.npy')
bank=np.load('hour/bank.npy',mmap_mode='r')[992:1000]
frame=trial['t']
data=np.load('hour/L1_frames.npy',mmap_mode='r')[meta['valid'].index(frame)]
h=a.waveform(*trial['param'])
norm=np.sqrt(4*a.DF*np.sum(abs(h)**2/psd))
scale=-trial['target']/(np.sqrt(2)*norm)
x=data+h*scale*np.exp(1j*trial['phase'])*a.ROOTS[(-trial['l']*a.K)%a.N]
k=998
ticks=[1780497,1780498]
where=np.array(ticks)-frame*1024
out=dict(trial=trial,template=k,ticks=ticks)
for bits in (64,32):
    h=prepare_bank(bank,weights(bank,psd),bits)
    spec=prepare_x(x,psd,bits)
    for kind in ('cpp','gpu'):
        if kind=='cpp':
            e=engine('cpp',h,8)
            e.x[:]=spec
        else:
            e=GPU(h,8,save=True)
            e.upload(spec)
        z=e.execute(0)[k%8]
        a_list=triggers(z,e.q[k%8,LO:HI],make_bands(bank[k%8],psd),frame)
        chosen=[p for p in a_list if p.t in ticks]
        assert len(chosen)==1
        tag=kind+str(bits)
        root=Path('phase2') if kind=='cpp' else P/'large'
        s=np.memmap(root/f'{tag}_L1.bin',mode='r',dtype=SINGLE)
        stored=s[(s['trial']==83)&(s['k']==k)&np.isin(s['t'],ticks)]
        assert len(stored)==1 and int(stored['t'][0])==chosen[0].t
        winners=[r for r in table(root/f'{tag}_trials.csv') if r['id']=='83']
        out[tag]=dict(snr=abs(z)[where].tolist(),selected=chosen[0].t,winners=winners)
        if kind=='gpu':e.close()
print(json.dumps(out,indent=2))
