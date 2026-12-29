"""Offline checks for the five controls, injections, and slide statistics."""
import collections, csv, json, math
from pathlib import Path


def check(ok,message):
    if not ok:
        raise ValueError(message)


def read(key):
    with open("results/"+key+".csv") as f:
        return list(csv.DictReader(f))


def tests():
    import audit as a
    import numpy as np
    a.check_lock()
    run = json.loads(Path("results/run.json").read_text())
    check(run["protocol"]==a.LOCK,"Run lock")
    check([s["event"] for s in run["slices"]]==a.NAMES,"Input list")
    masks,origins = {},{}
    for row in run["slices"]:
        name = row["event"]
        good = np.ones(512,bool)
        origins[name] = row["origin"]
        for d in ("H1","L1"):
            start,x,v,flags = a.load(name,d)
            check(start==origins[name] and flags==row["flags"][d],"Metadata or flags")
            check(None not in flags.values(),"Missing flag")
            good &= v
        frames = [t for t in range(0,481,16) if all(good[t:t+32])]
        mask = {i for t in frames for i in range(t+8,t+24) if not 232<=i<280}
        check(len(mask)==row["live"] and row["valid_frames"]==frames,"Live mask")
        masks[name]=mask
    check(sum(map(len,masks.values()))==run["blind_seconds"],"Blind exposure")
    slides = read("slides")
    counts,background = collections.Counter(),collections.defaultdict(list)
    pairs = read("pairs")
    singles = read("singles")
    index = {(r["event"],r["detector"],r["template"],int(r["tick"])):r for r in singles}
    for r in singles:
        check(int(r["tick"])//1024 in masks[r["event"]] and float(r["snr"])>=4,"Single mask")
    for r in pairs:
        name,s,m = r["event"],int(r["shift_s"]),r["mode"]
        counts[name,s,m]+=1
        h,l = [float(r[d+"_gps"])-origins[name] for d in "hl"]
        check(all(int(x) in masks[name] and x>=0 for x in (h,l,h-s,l+s)),"Overlap")
        check(abs(h-l-s)<=.012 and (h-l-s)*1000==float(r["lag_ms"]),"Lag")
        score = 0
        for d,t in zip("hl",(h,l)):
            src = index[name,d.upper()+"1",r["template"],round(t*1024)]
            rho,c = float(src["snr"]),float(src["chi"])
            check(rho==float(r[d+"_snr"]) and c==float(r[d+"_chi"]),"Single provenance")
            if m=="veto":
                check(c<=3,"Veto")
                rho /= max(1,(1+c**3)/2)**(1/6)
            score += rho**2
        check(math.isclose(math.sqrt(score),float(r["rank"]),rel_tol=1e-12),"Rank")
        if s:
            background[m].append(float(r["rank"]))
    total = 0
    seen = set()
    for r in slides:
        n,s = r["event"],int(r["shift_s"])
        seen.add((n,s))
        overlap = sum((i-s in masks[n]) for i in masks[n])
        check(int(r["seconds"])==overlap,"Slide exposure")
        for m in ("veto","raw"):
            check(counts[n,s,m]==int(r[m]),"Pair count")
        if s:
            total+=overlap
    check(seen=={(n,s) for n in a.NAMES for s in range(-200,201)}
          and total==run["slide_seconds"],"Slide grid")
    def rate(m,r):
        tail=sum(x>=float(r["rank"]) for x in background[m])
        check(math.isclose(float(r["far_day"]),(1+tail)*86400/total),"FAR")
        return tail
    fg = [r for r in pairs if int(r["shift_s"])==0]
    for r in fg:
        check(rate(r["mode"],r)==int(r["tail"]),"Tail")
    controls = read("controls")
    check([r["event"] for r in controls]==a.NAMES,"Controls")
    for r in controls:
        h,l = float(r["h_gps"]),float(r["l_gps"])
        ref = a.catalog(r["event"])["GPS"]
        rho = math.hypot(float(r["h_snr"]),float(r["l_snr"]))
        check((h-l)*1000==float(r["lag_ms"]) and math.isclose(rho,float(r["network"])),"Control data")
        good = (max(abs(h-ref),abs(l-ref))<=.10 and abs(h-l)<=.012 and rho>=8 and
                max(float(r["h_chi"]),float(r["l_chi"]))<=3)
        check(good==bool(int(r["recovered"])),"Recovery")
    trials = read("injections")
    grid = {(r["event"],int(r["template"]),int(r["target"]),int(r["trial"])) for r in trials}
    check(len(grid)==len(trials) and grid=={(n,k,v,i) for n in masks for k in (1,8,14)
          for v in (6,8,10,12,16) for i in range(8)},"Injection grid")
    for r in trials:
        check(int(r["h_tick"])//1024 in masks[r["event"]] and
              abs(int(r["h_tick"])-int(r["l_tick"]))<=9,"Injection timing")
        passed=False
        if int(r["best"])>=0:
            passed=(1+rate("veto",r))*86400<=total
        check(passed==bool(int(r["passed"])),"Injection threshold")
    # End-to-end normalization in the absence of noise, off the integer-second grid.
    bank=np.array([a.waveform(*a.BANK[1])])
    filt=a.Filter(bank,np.ones(len(a.K))*1e-46)
    tick=16385
    peak=filt.triggers(bank[0]*12/filt.norm[0]*a.ROOTS[(-a.K*tick)%a.N],0)[0][0]
    check(peak.t==tick and abs(peak.snr-12)<1e-9 and peak.chi<1e-12,"Noiseless calibration")
    eff = read("efficiency")
    check(len(eff)==15, "Efficiency table")
    for row in eff:
        group = [r for r in trials if (r["template"],r["target"])==(row["template"],row["target"])]
        check(len(group)==int(row["trials"])==40 and
              sum(int(r["best"])>=0 for r in group)==int(row["recovered"]) and
              sum(int(r["passed"]) for r in group)==int(row["passed"]), "Efficiency totals")
    passed=sum(r["mode"]=="veto" and float(r["far_day"])<=1 for r in fg)
    print(f"Checked {len(controls)} controls, {len(slides)} slice offsets, {len(trials)} injections and {len(pairs)} pairs. Significant blind pairs = {passed}.")


if __name__ == "__main__":
    tests()
