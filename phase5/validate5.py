"""Offline reference checks. The timed path never requests full-lag copies."""
from pathlib import Path
import sys,math,os,shutil,time
import numpy as np
from compare import a,make_bands,triggers
from engines import N,LO,HI,DF,SCALE,prepare_bank,prepare_x,weights,engine,pycbc_cpu
from numeric import Stats,series
from device import Device
from phase2 import rows,SINGLE
from phase2_compare import measure
from coincidence import PAIR,write,summary as efficiency_summary
from differences import table,diffs,summary
from replay_check import efficiency
from summary import load,save
from verify import ok
from admission import wait_for_memory
D=Path('phase5')
SMALL=D/'small'
LARGE=D/'large'
REF=Path('phase3/large')
T_RUN=D/'runs/1000-1-device'
stats=Stats()
counters=dict(queries=0,samples=0,different_GPU_values=0,conflict_ties=0,plateaus=0,
              compared_flags=0,rejected=0)
def progress(label):
    free=shutil.disk_usage('.').free/2**30
    assert free>105
    print(time.strftime('%FT%TZ',time.gmtime()),label,os.getloadavg(),round(free,2),flush=True)
class Trigger:
    def __init__(self,row,flag):
        self.t=int(row['t'])
        self.snr=float(row['snr'])
        self.chi=float(row['chi'])
        self.rw=float(row['rw'])
        self.rejected=bool(flag)
    def __iter__(self):
        return iter((self.t,self.snr,self.chi,self.rw))
def cluster_flags(rows,veto=True):
    ordered=sorted((p for p in rows if not veto or not (p.h.rejected or p.l.rejected)),
                   key=lambda p:p.rank if veto else p.raw,reverse=True)
    keep=[]
    for p in ordered:
        if all(abs(q.h.t-p.h.t)>.25*a.RATE for q in keep):keep.append(p)
    return keep
def groups(hits,flags,k):
    out=[[] for _ in range(k)]
    assert len(hits)==len(flags)
    for h,flag in zip(hits,flags):
        out[int(h['k'])].append(Trigger(h,flag))
    return out

class Checked:
    def __init__(self,bank,psd):
        from pycbc.filter.matchedfilter import sigmasq
        self.psd=psd
        self.norm=weights(bank,psd)
        ps=series(psd*SCALE**2,64,1,True)
        ref=np.array([sigmasq(series(h*SCALE,64),ps,30,HI*DF)**.5 for h in bank])
        stats.add('norm_vs_pycbc64',self.norm,ref,64,[counters['queries']],True)
        self.k=len(bank)
        self.b=b=5 if self.k==15 else 8
        self.bands=[make_bands(h,psd) for h in bank]
        h=prepare_bank(bank,self.norm,64)
        self.dev=Device(h,b,self.bands)
        self.cpu=engine('cpp',h,b)
        self.z=np.empty((self.k,N),np.complex128)
        if self.k==15:
            self.dev.fft.q=np.empty_like(self.dev.fft.z)
            self.dev.fft.ptr=self.dev.fft.q.ctypes.data
    def run(self,x,t,scan=True):
        d=self.dev
        before=(d.ties,d.plateaus)
        row=prepare_x(x,self.psd,64)
        hit,flags=d.frame(row,t,blind=scan,check=self.z)
        assert np.array_equal(flags,hit['chi']>3)
        counters['compared_flags']+=len(flags)
        counters['rejected']+=int(flags.sum())
        counters['conflict_ties']+=d.ties-before[0]
        counters['plateaus']+=d.plateaus-before[1]
        self.cpu.x[:]=row
        original=[]
        for j in range(self.k//self.b):
            m=j*self.b
            actual=self.z[m:m+self.b]
            ref=d.fft.execute(j)
            loc=[counters['queries'],t,m]
            counters['samples']+=actual.size
            if not np.array_equal(actual,ref):
                counters['different_GPU_values']+=int(np.count_nonzero(actual!=ref))
                stats.add('new_vs_original_gpu64_changed_batches',actual,ref,64,loc)
            cpu=self.cpu.execute(j)
            stats.add('new_vs_fftw64',actual,cpu,64,loc)
            if self.k==15:
                for q,z in enumerate(ref):
                    original.append(triggers(z,d.fft.q[q,LO:HI],self.bands[m+q],t))
        if self.k==15:
            result=measure(hit,rows(original,-1),True,64)
            ok(result)
        counters['queries']+=1
        return hit,flags
    def triggers(self,x,t):
        return groups(*self.run(x,t),self.k)

def finish(folder,name,expected):
    stats.save(folder/f'{name}_errors.json')
    save(folder/f'{name}_checks.json',counters)
    print(counters,flush=True)
    assert stats.data['new_vs_fftw64']['n']==counters['samples']==expected
    assert all(v['bad']==v['nonfinite']==0 for v in stats.data.values())

def small():
    a.Filter=Checked
    a.cluster=cluster_flags
    a.OUT=SMALL
    a.main()
    efficiency()
    finish(SMALL,'control',1472*15*N)
    out={'summary':summary(SMALL)}
    for label,folder in [('gpu',Path('phase3/small/gpu64')),('cpu',Path('phase1/cpp64'))]:
        ref=out[label]={}
        assert (SMALL/'run.json').read_bytes()==(folder/'run.json').read_bytes()
        with np.load(SMALL/'psd.npz') as x,np.load(folder/'psd.npz') as y:
            assert x.files==y.files and all(np.array_equal(x[f],y[f]) for f in x.files)
        for tab,keys in [('bank','template'),('controls','event'),('injections','event template target trial'),
                  ('pairs','event mode shift_s template h_gps l_gps'),('singles','event detector template tick'),
                  ('efficiency','template target'),('slides','event shift_s')]:
            ref[tab]=diffs(table(SMALL/(tab+'.csv')),table(folder/(tab+'.csv')),keys.split(),64)
            save(SMALL/'comparison.json',out)
            ok(ref[tab])
    print(out['summary'])

def large(det):
    bank=np.load('hour/bank.npy',mmap_mode='r')
    p=np.load(f'hour/{det}_psd.npy')
    frames=np.load(f'hour/{det}_frames.npy',mmap_mode='r')
    info=load('hour/metadata.json')
    trials=load('hour/trials.json')
    assert len(trials)==84
    v=Checked(bank,p)
    streams={label:np.memmap(path,mode='r',dtype=SINGLE) for label,path in (
             ('gpu',REF/f'gpu64_{det}.bin'),('cpu',Path('phase2')/f'cpp64_{det}.bin'))}
    checks={}
    for i in (0,len(frames)//2,len(frames)-1):
        t=info['valid'][i]
        blind=t in info['blind']
        hit,flags=v.run(frames[i],t,blind)
        for label,stream in streams.items():
            expect=stream[(stream['trial']==-1)&(stream['t']>=(t+8)*1024)&(stream['t']<(t+24)*1024)]
            if not blind:
                assert len(hit)==len(expect)==0
                continue
            key=f'{label}_frame_{i}'
            checks[key]=measure(hit,expect,True,64)
            ok(checks[key])
    by_time=dict(zip(info['valid'],frames))
    sign=1 if det=='H1' else -1
    tick='h' if det=='H1' else 'l'
    with (LARGE/f'{det}.bin').open('wb') as f,(LARGE/f'{det}.reject').open('wb') as vf:
        for trial in trials:
            t=trial['t']
            assert t in info['blind']
            h=a.waveform(*trial['param'])
            norm=np.sqrt(4*DF*np.sum(abs(h)**2/p))
            scale=sign*trial['target']/(np.sqrt(2)*norm)
            wave=h*scale*np.exp(1j*trial['phase'])*a.ROOTS[(-trial[tick]*a.K)%N]
            assert abs(np.sqrt(8*DF*np.sum(abs(wave)**2/p))-trial['target'])<1e-11
            hit,flags=v.run(by_time[t]+wave,t)
            hit['trial']=trial['id']
            hit.tofile(f)
            flags.tofile(vf)
            if trial['id']%10==0:progress((det,trial['id']))
    v.dev.close()
    finish(LARGE,det,87*1000*N)
    hits=np.memmap(LARGE/f'{det}.bin',mode='r',dtype=SINGLE)
    for name,stream in streams.items():
        ref=stream[np.searchsorted(stream['trial'],0):]
        checks[name+'_injections']=measure(hits,ref,True,64)
        save(LARGE/f'{det}_comparison.json',checks)
        ok(checks[name+'_injections'])

def compare_trials():
    streams=[]
    for det in a.DETS:
        hits=np.memmap(LARGE/f'{det}.bin',mode='r',dtype=SINGLE)
        flags=np.fromfile(LARGE/f'{det}.reject',dtype='u1')
        assert np.array_equal(flags,hits['chi']>3)
        streams.append((hits,flags))
    modes=('raw','veto')
    bg={}
    for m in modes:
        pairs=np.memmap(T_RUN/f'{m}.bin',mode='r',dtype=PAIR)
        bg[m]=np.sort(pairs['rank'][pairs['s']!=0])
    seconds=load(T_RUN/'result.json')['slide_s']
    out=[]
    for trial in load('hour/trials.json'):
        both=[]
        for hits,flags in streams:
            lo,hi=np.searchsorted(hits['trial'],[trial['id'],trial['id']+1])
            both.append(groups(hits[lo:hi],flags[lo:hi],1000))
        pp=a.pairs(*both)[0]
        h=trial['t']*a.RATE+trial['h']
        l=trial['t']*a.RATE+trial['l']
        for mode in modes:
            selected=cluster_flags(pp,veto=mode=='veto')
            match=next((p for p in selected if max(abs(h-p.h.t),abs(l-p.l.t))<=.05*a.RATE),None)
            rank=(match.raw if mode=='raw' else match.rank) if match else 0.
            far=a.far(bg[mode],rank,seconds)[1] if match else None
            out.append(dict(id=trial['id'],mode=mode,target=trial['target'],best=match.k if match else -1,
                     h=match.h.t if match else None,l=match.l.t if match else None,rank=rank,far_day=far,
                     passed=int(far is not None and far<=1)))
    write(LARGE/'trials.csv',out)
    stats={m:efficiency_summary([r for r in out if r['mode']==m]) for m in modes}
    stats['by_target']={str(t):efficiency_summary([r for r in out if r['mode']=='veto' and r['target']==t])
                        for t in (6,7.5,8,8.5,10,12,16)}
    save(LARGE/'recovery.json',stats)
    print(stats['raw'],stats['veto'])
    checks={}
    for label,ref in [('gpu',REF/'gpu64_trials.csv'),('cpu',Path('phase2/cpp64_trials.csv'))]:
        checks[label]=diffs(table(LARGE/'trials.csv'),table(ref),['id','mode'],64)
        save(LARGE/'comparison.json',checks)
        ok(checks[label])
if __name__=='__main__':
    assert __debug__
    a.check_lock()
    part=sys.argv[1]
    wait_for_memory(3100 if part in a.DETS else 1900)
    progress(part)
    if part=='trials':compare_trials()
    else:
        pycbc_cpu()
        if part=='small':small()
        elif part in a.DETS:large(part)
        else:raise ValueError(part)
    progress('done')
