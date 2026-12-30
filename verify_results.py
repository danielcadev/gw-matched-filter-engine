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

# V2 uses the contemporaneous references in the same round.
runs = read("phase6_v2/timings.csv")
checks = read("phase6_v2/checks.json")
assert len(runs) == len(checks) == 18
far_count = 0
exceeded = []
for hour in ("150914", "190412"):
    times = {}
    for kind in ("cpu", "gpu", "v2"):
        rows = [r for r in runs if r["hour"] == hour and r["kind"] == kind]
        assert sorted(int(r["round"]) for r in rows) == [1, 2, 3]
        times[kind] = median(float(r["wall_s"]) for r in rows)
    for rep in range(1, 4):
        actual = checks[f"{hour}-{rep}-v2"]
        for kind in ("cpu", "gpu"):
            baseline = checks[f"{hour}-{rep}-{kind}"]
            for site in ("H1", "L1"):
                assert actual[site] == baseline[site]
            for branch in ("raw", "veto"):
                got, ref = actual["pairs"][branch], baseline["pairs"][branch]
                for key in ("foreground", "background", "identity_sha256", "tails_far_sha256"):
                    assert got[key] == ref[key]
            if hour == "190412":
                for e in (actual["event"], baseline["event"]):
                    assert e["veto"]["position"] == 1 and e["k"] == event["k"]
                    assert e["veto"]["far_day"] == event["far_day"]
                    assert all(e[d]["tick"] == event[d]["tick"] for d in ("H1", "L1"))
        far_count += sum(actual["pairs"][m]["foreground"] for m in ("raw", "veto"))
    diag = read(f"phase6_v2/final/{hour}/summary.json")
    for site in ("H1", "L1"):
        frames = read(f"phase6_v2/final/{hour}/{site}_frames.json")
        assert len(frames) == 225
        assert sum(x["errors32"] for x in frames) == diag[site]["errors32"]
        exceeded.extend(x for x in frames if x["errors32"])
        assert not any(diag[site][k] for k in ("lost", "local_lost", "nonfinite", "errors64",
                                               "errors32_outside_fully_recomputed_frames"))
    print(f"GW{hour}: v2 {times['v2']:.3f} s, {times['cpu']/times['v2']:.2f}x CPU, "
          f"{times['gpu']/times['v2']:.2f}x phase 5 GPU")
assert len(exceeded) == 5 and all(x["dense"] == 1000 for x in exceeded)
assert sum(x["errors32"] for x in exceeded) == 59499
assert far_count == 5319
print(f"V2 identity and FAR fingerprints match both references for {far_count} foreground rows")

sweep = read("o4a_sweep/summary.json")
hours = read("o4a_sweep/hours.csv")
fg = read("o4a_sweep/foreground.csv")
assert len(hours) == 24 and sum(int(h["end_gps"]) - int(h["start_gps"]) for h in hours) == 86400
assert all(int(x["end_gps"]) <= int(y["start_gps"]) for x, y in zip(hours, hours[1:]))
assert all(int(h["slides_s"]) == seconds for h in hours)
wall = sum(float(h["wall_s"]) for h in hours)
assert abs(wall - sweep["wall_s"]) < 1e-9
assert len(fg) == sweep["veto_foreground"] == sum(int(h["veto_foreground"]) for h in hours)
for row in fg:
    assert float(row["far_day"]) == (int(row["tail"]) + 1) * 86400 / seconds
controls = [r for r in fg if r["control"]]
assert [r["control"] for r in controls] == sweep["matched"] and len(controls) == 3
assert all(r["position"] == "1" for r in controls)
passing = [r for r in fg if float(r["far_day"]) < 1]
assert len(passing) == sweep["veto_under_1d"] == 2 and all(r["control"] for r in passing)
replays = read("o4a_sweep/pycbc-controls.json")
assert set(replays) == {r["id"] for r in controls}
verified = 0
for hour, replay in replays.items():
    for key in ("H1", "L1", "raw", "veto", "slides", "raw_fg", "veto_fg"):
        record = replay[key]
        assert not any(record.get(x) for x in ("missing", "extra", "errors", "order_diff",
                                                "order_positions_different", "veto_changes"))
        assert all(f["bad"] == 0 for f in record.get("fields", {}).values())
    for mode in ("raw", "veto"):
        n = int(hours[int(hour)][mode + "_foreground"])
        assert replay[mode + "_fg"]["ref"] == replay[mode + "_fg"]["actual"] == n
        verified += n
assert verified == 3595
print(f"O4a: {wall:.2f} s, {86400/wall:.1f}x real time, {len(controls)} controls, "
      f"{len(passing)} below 1/day, 0 unassociated, {verified} matching full-hour PyCBC FARs")
