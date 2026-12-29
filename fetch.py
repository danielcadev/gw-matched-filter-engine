"""Download only the selected GWOSC files and recover the control slices."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import h5py
import numpy as np

DATA = Path("data")
NAMES = ["GW150914", "GW151226", "GW170104", "GW170814", "GW190521_074359"]
START, LENGTH, FS = 1792, 512, 4096


def catalog(name):
    return next(iter(json.loads((DATA / (name + ".json")).read_text())["events"].values()))


def source(name, det):
    return next(s for s in catalog(name)["strain"] if s["format"] == "hdf5"
                and s["sampling_rate"] == FS and s["duration"] == 4096 and s["detector"] == det)


def download(url, path, sha256=None):
    if not url.startswith("https://gwosc.org/"):
        raise ValueError(url)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    if not path.exists():
        print("Downloading", url, flush=True)
        subprocess.run(["curl", "-q", "-fsSL", "--retry", "5", "--retry-all-errors",
                        "--connect-timeout", "25", "--max-time", "600",
                        "-o", str(part), url], check=True)
    with (path if path.exists() else part).open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if sha256 and sha256 != actual:
        raise ValueError(f"GWOSC file hash mismatch for {path}")
    if not path.exists():
        part.rename(path)
    print(actual, path, flush=True)


def extract(name, det, path):
    s = source(name, det)
    with h5py.File(path, "r") as f:
        assert f["meta/GPSstart"][()] == s["GPSstart"]
        assert f["meta/Detector"][()].decode() == det
        assert f["strain/Strain"].attrs["Xspacing"] == 1/FS
        rows = {"start": s["GPSstart"] + START}
        for key, group, title in [("dq","simple","DQ"), ("inj","injections","Inj")]:
            group = f["quality/"+group]
            rows[key] = group[title+"mask"][START:START+LENGTH]
            rows[key+"_names"] = group[title+"Shortnames"][:].astype("U")
        rows["strain"] = f["strain/Strain"][START*FS:(START+LENGTH)*FS]
    np.savez(DATA / f"{name}-{det}.npz", **rows)


def controls():
    hour = json.loads((DATA / "hour.json").read_text())
    for name in NAMES:
        for det in ("H1", "L1"):
            url = source(name, det)["url"]
            if name == "GW150914":
                assert url == hour[det]["url"]
                path = Path("hour") / f"{det}.h5"
                download(url, path, hour[det]["sha256"])
            else:
                path = DATA / f"{name}-{det}.h5"
                download(url, path)
            extract(name, det, path)


def gw190412():
    folder = Path("phase5_5")
    for det, files in json.loads((folder / "data.json").read_text())["inputs"].items():
        for label in ("early", "late"):
            row = files[label]
            download(row["url"], folder / f"{det}-{label}.h5", row["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("controls", "GW190412"))
    if parser.parse_args().dataset == "controls":
        controls()
    else:
        gw190412()
