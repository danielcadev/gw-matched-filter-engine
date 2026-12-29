"""Validate GWOSC provenance and prepare the fixed PSD, frames, bank and new trials."""
from pathlib import Path
import csv, hashlib, json, time, os
import h5py, numpy as np
import audit as a
from fetch import source
from replay_check import wilson
D=Path("hour")
name="GW150914"
def digest(p):
    with open(p,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def ranges(mask,origin):
    edges=np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)
    return (edges+origin).tolist()

def read(d):
    p=D/(d+'.h5')
    src=source(name,d)
    with h5py.File(p,'r') as f:
        gps=int(f['meta/GPSstart'][()])
        y=f['strain/Strain']
        assert f['meta/Detector'][()].decode()==d and gps==src['GPSstart']==1126257415
        assert y.shape==(4096*a.FS,) and y.attrs['Xspacing']==1/a.FS
        assert y.attrs['Xstart']==gps
        x=y[:]
        valid=np.isfinite(x.reshape(-1,a.FS)).all(1)
        holes={'nonfinite':ranges(~valid,gps)}
        with np.load(f'data/{name}-{d}.npz') as old:
            np.testing.assert_array_equal(x[1792*a.FS:2304*a.FS],old['strain'])
            for key,group,title,labels in [('dq','simple','DQ',['DATA','CBC_CAT1','CBC_CAT2']),
                    ('inj','injections','Inj',['NO_CBC_HW_INJ','NO_BURST_HW_INJ'])]:
                g=f['quality/'+group]
                names=list(g[title+'Shortnames'][:].astype('U'))
                bits=g[title+'mask'][:]
                np.testing.assert_array_equal(bits[1792:2304],old[key])
                np.testing.assert_array_equal(names,old[key+'_names'])
                for label in labels:
                    if label not in names:
                        holes[label]=None
                        continue
                    ok=(bits & (1<<names.index(label)))!=0
                    valid &= ok
                    holes[label]=ranges(~ok,gps)
    meta=dict(gps=gps,fs=a.FS,samples=len(x),sha256=digest(p),url=src['url'],
              excluded_by_flag_gps=holes,excluded_gps=ranges(~valid,gps),overlap_512s_exact=True)
    return x,valid,meta

def make_bank():
    params=(a.BANK+[(m,n,s) for m in range(21,46) for n in range(9,19)
                 for s in (-.3,-.1,.1,.3)])[:1000]
    assert len(set(params))==1000
    bank=np.lib.format.open_memmap(D/'bank.npy',mode='w+',shape=(1000,len(a.K)),dtype=np.complex128)
    hashes=set()
    with open(D/'bank.csv','w') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['id','m1','m2','spin','sha256_c128'])
        for k,param in enumerate(params):
            h=a.waveform(*param)
            assert np.isfinite(h).all() and np.any(h)
            key=hashlib.sha256(h).hexdigest()
            hashes.add(key)
            writer.writerow([k,*param,key])
            bank[k]=h
    bank.flush()
    assert len(hashes)==1000
    return params, hashes

def main():
    a.check_lock()
    t0=time.perf_counter()
    records=[read(d) for d in a.DETS]
    live=records[0][1] & records[1][1]
    gps=records[0][2]['gps']
    starts=list(range(240,3825,16))
    assert len(starts)==225 and starts[-1]+24==3848
    valid=[t for t in starts if live[t:t+32].all()]
    # Exclude every full frame intersecting the reserved 48 seconds.
    blind=[t for t in valid if t+32<=1792+232 or t>=1792+280]
    print('Frames',len(valid),'blind',len(blind),flush=True)
    for d,(x,v,meta) in zip(a.DETS,records):
        print(d,meta,flush=True)
        spectra,psd=a.prepare(x,valid,blind)
        np.save(D/(d+'_frames.npy'),np.stack([spectra[t] for t in valid]))
        np.save(D/(d+'_psd.npy'),psd)
        del spectra
    t1=time.perf_counter()
    params,hashes=make_bank()
    t2=time.perf_counter()
    rng=np.random.default_rng(29122026)
    trials=[]
    for param in ((22.1,11.05,-.1),(32.1,14.05,.1),(40.1,16.05,.3)):
        assert param not in params and hashlib.sha256(a.waveform(*param)).hexdigest() not in hashes
        for target in (6,7.5,8,8.5,10,12,16):
            for trial in range(4):
                t=int(rng.choice(blind))
                h=int(rng.integers(10*a.RATE,22*a.RATE))
                l=h+int(rng.integers(-9,10))
                phase=float(rng.uniform(0,2*np.pi))
                trials.append(dict(id=len(trials),param=param,target=target,trial=trial,t=t,h=h,l=l,phase=phase))
    (D/'trials.json').write_text(json.dumps(trials,indent=2)+'\n')
    info=dict(inputs={d:r[2] for d,r in zip(a.DETS,records)},origin=gps,
              central_gps=[gps+248,gps+3848],excluded_frames=[t for t in starts if t not in valid],
              valid=valid,blind=blind,live_s=16*len(valid),blind_s=16*len(blind),
              read_check_condition_psd_s=t1-t0,bank_s=t2-t1,distinct_templates=len(hashes),
              load=os.getloadavg())
    (D/'metadata.json').write_text(json.dumps(info,indent=2)+'\n')
    print({k:v for k,v in info.items() if k not in ('valid','blind','inputs')})
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bank-only', action='store_true')
    D.mkdir(exist_ok=True)
    if parser.parse_args().bank_only:
        a.check_lock()
        make_bank()
    else:
        main()
