"""Blind singles and fixed trial singles on 1000 templates, same postprocessing for all."""
import json,sys,os,shutil,time
from pathlib import Path
if __name__=="__main__":
    from admission import wait_for_memory
    wait_for_memory(2400)
import numpy as np
from compare import a,Validator,NAMES,Stats

D=Path('phase2')
SINGLE=np.dtype([('trial','i2'),('k','i2'),('t','i4'),('snr','f8'),('chi','f8'),('rw','f8')])
def rows(groups,trial):
    return np.array([(trial,k,*tr) for k,group in enumerate(groups) for tr in group],dtype=SINGLE)

def scan(det):
    a.check_lock()
    meta=json.loads(Path('hour/metadata.json').read_text())
    trials=json.loads(Path('hour/trials.json').read_text())
    bank=np.load('hour/bank.npy',mmap_mode='r')
    psd=np.load(f'hour/{det}_psd.npy')
    data=np.load(f'hour/{det}_frames.npy',mmap_mode='r')
    frames=dict(zip(meta['valid'],data))
    stats=Stats()
    v=Validator(bank,psd,stats,det)
    ticks='h' if det=='H1' else 'l'
    sign=1 if det=='H1' else -1
    test={meta['valid'][j] for j in (0,len(data)//2,-1)}
    streams={key:(D/f'{key}_{det}.bin').open('wb') for key in NAMES}
    def save(results,trial):
        for key,groups in results.items():
            rows(groups,trial).tofile(streams[key])
    def progress(mode,i):
        free=shutil.disk_usage('.').free/2**30
        assert free>105
        print(det,mode,i,round(time.monotonic()-start,2),time.strftime('%FT%T'),os.getloadavg(),round(free,2),flush=True)
        stats.save(D/f'numeric_{det}.json')
    start=time.monotonic()
    for i,t in enumerate(meta['valid']):
        if t not in meta['blind'] and t not in test:continue
        r=v.run(frames[t],t,'noise',check=t in test,full_direct=t in test,scan=t in meta['blind'])
        if t in meta['blind']:save(r,-1)
        if i%10==0:progress('data',i)
    for trial in trials:
        t=trial['t']
        assert t in meta['blind']
        h=a.waveform(*trial['param'])
        norm=np.sqrt(4*a.DF*np.sum(abs(h)**2/psd))
        scale=sign*trial['target']/(np.sqrt(2)*norm)
        wave=h*scale*np.exp(1j*trial['phase'])*a.ROOTS[(-trial[ticks]*a.K)%a.N]
        assert abs(np.sqrt(8*a.DF*np.sum(abs(wave)**2/psd))-trial['target'])<1e-11
        r=v.run(frames[t]+wave,t,trial['id'],check=True)
        save(r,trial['id'])
        if trial['id']%4==0:progress('trial',trial['id'])
    for f in streams.values():f.close()
    progress('done',len(trials))
    print('Counts and pointwise exceptions:',{k:(r['n'],r['bad']) for k,r in stats.data.items()})

if __name__=='__main__':
    scan(sys.argv[1])
