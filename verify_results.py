"""Recompute the headline numbers from the published tables. Standard library only."""
import csv
import json
from pathlib import Path
from statistics import median

if not __debug__:
    raise RuntimeError("Run without -O to enable checks")
root = Path(__file__).resolve().parent / "measurements"


def read(path):
    with (root / path).open() as f:
        return list(csv.DictReader(f)) if path.endswith(".csv") else json.load(f)


def timing(phase, kind, bits=64):
    rows = read(f"phase{phase}/" + ("runs.csv" if phase == 3 else "passes.csv"))
    group = [r for r in rows if r.get("k", r.get("templates")) == "1000"
             and int(r.get("bits", 64)) == bits and r.get("kind", r.get("engine")) == kind]
    assert sorted(r["rep"] for r in group) == ["1", "2", "3"]
    seconds = median(float(r["wall_s"]) for r in group)
    print(f"Phase {phase} {kind:7} FP{bits} {seconds:7.2f} s")
    return seconds


controls = read("phase1/controls.csv")
assert len(controls) == sum(int(r["recovered"]) for r in controls) == 5
for item in read("phase1/comparison.json")["summary"].values():
    assert (item["controls"], item["trials"], item["recovered"], item["passed"]) == (5, 600, 549, 486)
trials = read("phase5/recovery.json")["veto"]
assert (trials["n"], trials["matched"], trials["passed"]) == (84, 81, 65)
print("5/5 controls, 549/600 in-bank and 81/84 off-grid injections recovered")

for bits in (64, 32):
    timing(2, "cpp", bits)
    timing(2, "pycbc", bits)
    timing(3, "cpp", bits)
    timing(3, "full", bits)
timing(4, "gpu")
cpu, prior, device = [timing(5, k) for k in ("cpu", "gpu", "device")]
print(f"Phase 5 {cpu/device:.2f}x CPU, {prior/device:.2f}x phase 4, {3600/device:.1f}x real time")
for kind, unit, divisor in [("gpu", "GiB", 2**30), ("device", "MiB", 2**20)]:
    sizes = [int(r["D2H_bytes"]) for r in read("phase5/passes.csv")
             if r["kind"] == kind and r["k"] == "1000"]
    assert len(sizes) == 3 and len(set(sizes)) == 1
    print(f"{kind} return volume {sizes[0] / divisor:.2f} {unit}")

run = read("phase5_5/result.json")
slides = read("phase5_5/slides.csv")
assert [int(r["shift_s"]) for r in slides] == list(range(-200, 201))
seconds = sum(int(r["seconds"]) for r in slides if int(r["shift_s"]))
assert seconds == run["background_seconds"] == 1342120
total = 0
for branch in ("raw", "veto"):
    gpu, cpu = [read(f"phase5_5/{b}_{branch}.csv") for b in ("gpu", "cpu")]
    assert len(gpu) == len(cpu) == int(slides[200][branch])
    for g, c in zip(gpu, cpu):
        assert all(g[k] == c[k] for k in ("k", "h", "l", "tail", "far_day"))
        assert float(g["far_day"]) == (1 + int(g["tail"])) * 86400 / seconds
        assert abs(float(g["rank"]) - float(c["rank"])) <= 2e-10 + 2e-11 * abs(float(c["rank"]))
    total += len(gpu)
assert total == 765
event, cpu_event, ref = [run[k]["veto"]["event"] for k in ("gpu", "cpu", "pycbc")]
assert all(event[k] == cpu_event[k] == ref[k] for k in ("k", "rank", "network", "tail", "far_day"))
assert all(event[d]["tick"] == cpu_event[d]["tick"] == ref[d]["tick"] for d in ("H1", "L1"))
assert event["position"] == run["gpu"]["veto"]["passing"] == 1 and event["tail"] == 0
assert int(gpu[0]["k"]) == event["k"] and float(gpu[0]["far_day"]) == event["far_day"]
chi = max(abs(event[d]["reduced_chi2"] - ref[d]["reduced_chi2"]) for d in ("H1", "L1"))
assert chi <= 1e-8 and all(v["bad"] == 0 for v in read("phase5_5/pycbc.json").values())
speedup = run["cpu"]["wall_s"] / run["gpu"]["wall_s"]
print(f"GW190412 {run['gpu']['wall_s']:.2f} s, {speedup:.2f}x CPU, SNR {event['network']:.4f}, "
      f"FAR {event['far_day']:.5f}/day, {total}/{total} equal FARs, max event chi-square delta {chi:.2e}")
