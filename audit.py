"""Frozen two-instrument matched filter, coincidence, null and injection audit."""
import os
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "2"
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import NamedTuple

import lal
import lalsimulation as lalsim
import numpy as np
from scipy import fft, signal
from fetch import NAMES, DATA, FS, LENGTH, catalog, source

LOCK = "5f9736cefbb97a2eb58d8a2043d2ec8b1985fabaad78d25699326a408f28d7e5"
OUT = Path("results")
RATE, N, DF = 1024, 32768, 1/32
K = np.arange(30*32, 450*32+1)
F = K * DF
ROOTS = np.exp(2j*np.pi*np.arange(N)/N)
BANK = [(15,8.5,s) for s in (.1,.2,.3)] + [(14,9,.2),(16,8,.2),
        (20,15,0),(23,20,0),(30,20,0),(36,24,0),(39,33,0),(45,35,0),
        (53,40,0),(36,24,-.1),(34,28,.07),(53,40,.1)]
INJECT = [1, 8, 14]
SNRS = [6,8,10,12,16]
DETS = ("H1", "L1")
HP = signal.butter(4,20,fs=FS,btype="highpass",output="sos")
TAPER = signal.windows.tukey(FS*32, .25)
SHIFTS = range(-200,201)


def check_lock():
    assert hashlib.sha256(Path("PROTOCOL.md").read_bytes()).hexdigest() == LOCK
    assert Path("PROTOCOL.sha256").read_text().split() == [LOCK, "PROTOCOL.md"]


def write(name, fields, rows):
    with (OUT / (name+".csv")).open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(fields.split())
        w.writerows(rows)


def chirp(i):
    a,b,_ = BANK[i]
    return (a*b)**.6/(a+b)**.2


def waveform(a,b,s):
    h, _ = lalsim.SimInspiralChooseFDWaveform(a*lal.MSUN_SI,b*lal.MSUN_SI,
          0,0,s,0,0,s,100e6*lal.PC_SI,0,0,0,0,0,DF,30,512,30,None,lalsim.IMRPhenomD)
    return h.data.data[K]


class Trigger(NamedTuple):
    t: int
    snr: float
    chi: float
    rw: float


class Pair(NamedTuple):
    k: int
    h: Trigger
    l: Trigger
    shift: int

    @property
    def raw(self):
        return math.hypot(self.h.snr, self.l.snr)

    @property
    def rank(self):
        return math.hypot(self.h.rw, self.l.rw)

    @property
    def lag(self):
        return (self.h.t-self.l.t-self.shift*RATE)*1000/RATE


class Filter:
    def __init__(self, bank, psd):
        power = 4*DF*abs(bank)**2/psd
        self.norm = np.sqrt(power.sum(axis=1))
        self.kernel = 4*DF*bank.conj()/(psd*self.norm[:,None])
        self.bands = []
        for p in power:
            cum = np.cumsum(p)/p.sum()
            cuts = np.r_[0, 1+np.searchsorted(cum, np.arange(1,8)/8)]
            weights = np.add.reduceat(p,cuts)/p.sum()
            assert np.all(weights>0)
            self.bands.append((cuts, weights))

    def triggers(self, spectrum, start):
        streams = []
        for k, kernel in enumerate(self.kernel):
            product = kernel*spectrum
            # Omitting the common frequency offset rotates all bands together.
            z = fft.ifft(product,n=N,norm="forward")
            amp = abs(z)
            peaks = signal.find_peaks(amp,height=4,distance=.10*RATE)[0]
            cuts, weights = self.bands[k]
            stream = []
            for i in peaks[(peaks>=8*RATE)&(peaks<24*RATE)]:
                phasor = ROOTS[((K-K[0])*i) % N]
                partial = np.add.reduceat(product*phasor, cuts)
                c = float(np.sum(abs(partial-weights*z[i])**2/weights)/14)
                rho = float(amp[i])
                rw = rho*((1+c**3)/2)**(-1/6) if c>1 else rho
                stream.append(Trigger(int(i)+start*RATE,rho,c,rw))
            streams.append(stream)
        return streams


def load(name,det):
    with np.load(DATA/f"{name}-{det}.npz") as f:
        start = int(f["start"])
        x = f["strain"]
        assert start == source(name,det)["GPSstart"]+1792 and x.shape==(FS*LENGTH,)
        valid = np.isfinite(x.reshape(-1,FS)).all(axis=1)
        flags = {}
        for key, required in [("dq",["DATA","CBC_CAT1","CBC_CAT2"]),
                              ("inj",["NO_CBC_HW_INJ","NO_BURST_HW_INJ"])]:
            labels = list(f[key+"_names"])
            for label in required:
                if label in labels:
                    mask = (f[key] & (1<<labels.index(label))) != 0
                    valid &= mask
                    flags[label] = int((~mask).sum())
                else:
                    flags[label] = None
        return start, x, valid, flags


def prepare(x, starts, blind):
    frames = {}
    periods = []
    for t in starts:
        y = signal.sosfiltfilt(HP,x[t*FS:(t+32)*FS])
        frames[t] = fft.rfft(y*TAPER)[K]/FS
        if t in blind:
            windows = np.lib.stride_tricks.sliding_window_view(y[8*FS:24*FS],4*FS)[::2*FS]
            freq,p = signal.periodogram(windows,fs=FS,window="hann",scaling="density")
            periods.extend(p)
    j = 2*np.arange(1,(len(periods)-1)//2+1)
    bias = 1+np.sum(1/(j+1)-1/j)
    psd = np.interp(F, freq, np.median(periods,axis=0)/bias)
    assert np.all(np.isfinite(psd)) and np.min(psd)>0
    return frames, psd


def pairs(hs,ls,live=None):
    """A pair has at most one admissible integer offset. Enumerate it exactly."""
    by_shift = {s:[] for s in (SHIFTS if live is not None else [0])}
    for k, (h,l) in enumerate(zip(hs,ls)):
        if not h or not l:
            continue
        diff = np.subtract.outer([x.t for x in h],[x.t for x in l])
        shifts = np.rint(diff/RATE).astype(int)
        ok = (abs(diff-shifts*RATE)<=.012*RATE) & (abs(shifts)<=(200 if live is not None else 0))
        for i,j in zip(*np.where(ok)):
            s = int(shifts[i,j])
            if live is not None:
                # Each trigger already lies on its own mask. Require the other mask too.
                a,b = h[i].t//RATE-s, l[j].t//RATE+s
                if not (0<=a<LENGTH and 0<=b<LENGTH and live[a] and live[b]):
                    continue
            by_shift[s].append(Pair(k,h[i],l[j],s))
    return by_shift


def cluster(rows, veto=True):
    ordered = sorted((p for p in rows if not veto or max(p.h.chi,p.l.chi)<=3),
                     key=lambda p: p.rank if veto else p.raw,reverse=True)
    keep = []
    for p in ordered:
        if all(abs(q.h.t-p.h.t)>.25*RATE for q in keep):
            keep.append(p)
    return keep


def injections(rng,bank,filters,frames,blind):
    for k in INJECT:
        for target in SNRS:
            for trial in range(8):
                t = int(rng.choice(blind))
                a = int(rng.integers(10*RATE,22*RATE))
                b = a+int(rng.integers(-9,10))
                phase = float(rng.uniform(0,2*np.pi))
                streams = []
                for i, tick in enumerate([a,b]):
                    scale = (-1)**i*target/(math.sqrt(2)*filters[i].norm[k])
                    wave = bank[k]*scale*np.exp(1j*phase)*ROOTS[(-tick*K)%N]
                    streams.append(filters[i].triggers(frames[i][t]+wave,t))
                hits = cluster(pairs(*streams)[0])
                a += t*RATE
                b += t*RATE
                hit = next((p for p in hits if max(abs(a-p.h.t),abs(b-p.l.t))<=.05*RATE),None)
                yield [k,chirp(k),target,trial,t,a,b,phase,hit.k if hit else -1,
                       hit.rank if hit else 0.0]


def exposure(live,s):
    return int(live.sum() if s==0 else (live[abs(s):]&live[:-abs(s)]).sum())


def far(null,rank,seconds):
    n = len(null)-int(np.searchsorted(null,rank))
    return n,(n+1)*86400/seconds


def describe(p,origin):
    return [p.k,origin+p.h.t/RATE,origin+p.l.t/RATE,p.lag,p.h.snr,p.l.snr,
            p.h.chi,p.l.chi,p.raw,p.rank]


def main():
    check_lock()
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(150914)
    bank = np.array([waveform(*b) for b in BANK])
    write("bank","template m1 m2 spin chirp_mass",[[i,*b,chirp(i)] for i,b in enumerate(BANK)])
    all_pairs, controls, trials, slides, singles, slices = [],[],[],[],[],[]
    psds = {"frequency":F}
    for name in NAMES:
        print("Processing",name,flush=True)
        ref = catalog(name)["GPS"]
        data = [load(name,d) for d in DETS]
        origin = data[0][0]
        assert origin==data[1][0]
        good = data[0][2] & data[1][2]
        starts = [t for t in range(0,481,16) if good[t:t+32].all()]
        blind = [t for t in starts if t<224 or t>256]
        live = np.zeros(LENGTH,dtype=bool)
        for t in blind:
            live[t+8:t+24] = True
        info = dict(event=name,origin=origin,reference=ref,valid_frames=starts,blind_frames=blind,
                    live=int(live.sum()),flags={d:r[3] for d,r in zip(DETS,data)})
        slices.append(info)
        if not blind:
            controls.append([name,ref,0]+[""]*10)
            continue
        frames,filters,streams,control = [],[],[],[]
        for d,(_,x,_,_) in zip(DETS,data):
            spectra,psd = prepare(x,starts,blind)
            psds[name+"_"+d] = psd
            filt = Filter(bank,psd)
            frames.append(spectra)
            filters.append(filt)
            streams.append([[] for _ in BANK])
            control.append(filt.triggers(spectra[240],240) if 240 in starts else [[] for _ in BANK])
            for t in blind:
                for k,group in enumerate(filt.triggers(spectra[t],t)):
                    streams[-1][k].extend(group)
                    singles.extend([name,d,k,*tr] for tr in group)
        c = cluster(pairs(*control)[0])
        hit = next((p for p in c if max(abs(origin+q.t/RATE-ref) for q in (p.h,p.l))<=.1),None)
        controls.append([name,ref,int(hit is not None and hit.raw>=8)]+
                        (describe(hit,origin) if hit else [""]*10))
        for s,group in pairs(*streams,live=live).items():
            raw,clean = cluster(group,False),cluster(group)
            slides.append([name,s,exposure(live,s),len(raw),len(clean)])
            for mode,rows in [("raw",raw),("veto",clean)]:
                all_pairs.extend((name,origin,mode,p) for p in rows)
        trials.extend([name,*r] for r in injections(rng,bank,filters,frames,blind))
    seconds = sum(r[2] for r in slides if r[1])
    nulls = {m:np.sort([p.rank if m=="veto" else p.raw for _,_,mode,p in all_pairs
                        if mode==m and p.shift]) for m in ("veto","raw")}
    rows = []
    for name,origin,mode,p in all_pairs:
        rank = p.rank if mode=="veto" else p.raw
        rows.append([name,mode,p.shift,*describe(p,origin),rank,
                     *(far(nulls[mode],rank,seconds) if not p.shift else ["",""])])
    for r in trials:
        rate = far(nulls["veto"],r[-1],seconds)[1] if r[-1] else None
        r.extend([rate,int(rate is not None and rate<=1)])
    fields = "template h_gps l_gps lag_ms h_snr l_snr h_chi l_chi network reweighted"
    write("controls","event reference recovered "+fields,controls)
    write("pairs","event mode shift_s "+fields+" rank tail far_day",rows)
    write("singles","event detector template tick snr chi reweighted",singles)
    write("slides","event shift_s seconds raw veto",slides)
    write("injections","event template chirp_mass target trial frame h_tick l_tick phase best rank far_day passed",trials)
    np.savez(OUT/"psd.npz",**psds)
    (OUT/"run.json").write_text(json.dumps(dict(protocol=LOCK,slices=slices,
        blind_seconds=sum(r["live"] for r in slices),slide_seconds=seconds),indent=2)+"\n")
    print("Audit complete",flush=True)


if __name__=="__main__":
    main()
