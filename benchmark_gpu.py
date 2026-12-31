"""Time the installed GPU CLI on both v2 hours and check each run against v2."""

import argparse
import csv
import json
import os
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from fetch import download
from gw_mf_engine import SearchResult, load_bank
from gw_mf_engine.search import _backend
from tests.test_regression import ROOT, check_local_floats, check_records, inputs


def fetch_inputs(data):
    """Fetch only the six checksummed GWOSC files needed for the two hours."""
    o1 = json.loads((ROOT / "data/hour.json").read_text())
    o3 = json.loads((ROOT / "phase5_5/data.json").read_text())["inputs"]
    for site in ("H1", "L1"):
        download(o1[site]["url"], data / f"hour/{site}.h5", o1[site]["sha256"])
        for part in ("early", "late"):
            row = o3[site][part]
            download(row["url"], data / f"phase5_5/{site}-{part}.h5", row["sha256"])


def read_output(out):
    def table(name):
        # For these full hours every CSV field is a number or a boolean.
        with (out / f"{name}.csv").open(newline="") as f:
            return [{k: json.loads(v.lower()) for k, v in row.items()} for row in csv.DictReader(f)]

    def arrays(*names):
        return {key: np.load(out / f"{key}.npy", mmap_mode="r") for key in names}

    return SearchResult(
        table("candidates"),
        table("raw"),
        table("slides"),
        arrays("H1", "L1"),
        arrays("raw", "veto"),
        json.loads((out / "summary.json").read_text()),
    )


def record_timing(path, hour, backend, wall_s, detectors):
    """Use the longer detector worker, as in the original HIP measurements."""
    site = max(detectors, key=lambda key: detectors[key]["seconds"]["total"])
    scan_s = detectors[site]["seconds"]["scan"]
    row = {
        "event": f"GW{hour}",
        "backend": backend,
        "wall_s": wall_s,
        "scan_s": scan_s,
        "scan_site": site,
        "outside_scan_s": wall_s - scan_s,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=row)
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(row)
    return scan_s


def run(hour, backend, data, bank, out, timings=None):
    spec = inputs(data, hour)
    cmd = ["gw-mf-engine", "search", "--backend", backend, "--precision", "hybrid"]
    cmd += ["--duration", "3600", "--bank", bank, "--details", "--out", out]
    for site in ("h1", "l1"):
        paths = spec[site]
        cmd.extend([f"--{site}", *(paths if isinstance(paths, list) else [paths])])
    cmd.extend(["--start", str(spec["start"])])
    for name in ("exclude", "exclude_background"):
        for start, stop in spec.get(name, []):
            cmd.extend(["--" + name.replace("_", "-"), str(start), str(stop)])

    start = time.perf_counter()
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    seconds = time.perf_counter() - start

    result = read_output(out)
    assert result.metadata["backend"] == backend and result.metadata["precision"] == "hybrid"
    check_records(result, hour)
    if "GW_MF_V2_RESULTS" in os.environ:
        check_local_floats(result, Path(os.environ["GW_MF_V2_RESULTS"]) / f"{hour}-1-v2")
    peaks = sum(len(records) for records in result.peaks.values())
    fars = len(result.raw) + len(result.candidates)
    scan = record_timing(
        timings or Path("bench") / f"{backend}.csv",
        hour,
        backend,
        seconds,
        result.metadata["detectors"],
    )
    print(
        f"GW{hour} {backend} wall_s={seconds:.6f} scan_s={scan:.6f}, "
        f"{peaks} peaks, {fars} FARs, v2 PASS",
        flush=True,
    )
    if hour == "190412":
        event = result.candidates[0]
        print(f"GW190412 #1, SNR {event['network_snr']:.4f}, FAR {event['far_per_day']:.5f}/day")
    return seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("cuda", "hip"))
    parser.add_argument("--fetch", action="store_true", help="Download and verify the six inputs")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--timings", type=Path, help="Append CSV rows (default bench/<backend>.csv)"
    )
    args = parser.parse_args()
    if not __debug__ or args.repeats < 1:
        parser.error("Enable Python assertions and use at least one repetition")
    try:
        _backend(args.backend)  # Fail before downloading if the requested GPU is unavailable.
    except RuntimeError as exc:
        parser.error(str(exc))
    data = Path(os.getenv("GW_MF_DATA", ROOT))
    if args.fetch:
        fetch_inputs(data)
    csv_bank = ROOT / "measurements/phase2/bank.csv"
    with tempfile.TemporaryDirectory() as tmp:
        npy_bank = Path(tmp) / "bank.npy"
        np.save(npy_bank, load_bank(csv_bank))
        for hour, bank in (("150914", csv_bank), ("190412", npy_bank)):
            times = []
            for _ in range(args.repeats):
                with tempfile.TemporaryDirectory(dir=tmp) as folder:
                    times.append(
                        run(hour, args.backend, data, bank, Path(folder) / "out", args.timings)
                    )
            print(f"GW{hour} median wall_s={statistics.median(times):.6f}", flush=True)


if __name__ == "__main__":
    main()
