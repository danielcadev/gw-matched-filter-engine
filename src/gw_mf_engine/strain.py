"""Read aligned GWOSC data and condition complete network frames."""

import hashlib
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import h5py
import numpy as np
from scipy import fft, signal

from .bank import BINS, DF, HI, LO, RATE, SCALE

QUALITY = (
    ("simple", "DQ", ("DATA", "CBC_CAT1", "CBC_CAT2")),
    ("injections", "Inj", ("NO_CBC_HW_INJ", "NO_BURST_HW_INJ")),
)


@dataclass(frozen=True)
class File:
    path: Path
    start: int
    end: int
    fs: int


def _files(paths, site):
    files = []
    for name in [paths] if isinstance(paths, (str, Path)) else paths:
        path = Path(name)
        with h5py.File(path, "r") as f:
            detector = f["meta/Detector"].asstr()[()]
            if site != detector:
                raise ValueError(f"Expected {site}, got {detector} in {path.name}")
            start, seconds = f["meta/GPSstart"][()], f["meta/Duration"][()]
            y = f["strain/Strain"]
            if int(start) != start or int(seconds) != seconds or seconds <= 0:
                raise ValueError(f"Invalid GPS or duration in {path.name}")
            start, seconds = int(start), int(seconds)
            fs = len(y) // seconds
            if (
                fs < RATE
                or y.shape != (fs * seconds,)
                or y.attrs["Xspacing"] != 1 / fs
                or y.attrs["Xstart"] != start
                or y.dtype.kind != "f"
            ):
                raise ValueError(f"Inconsistent strain metadata in {path.name}")
            files.append(File(path, start, start + seconds, fs))
    files.sort(key=lambda x: x.start)
    if not files or len({f.fs for f in files}) != 1:
        raise ValueError(f"Supply files at one sampling rate for {site}")
    if any(x.end > y.start for x, y in pairwise(files)):
        raise ValueError(f"Overlapping files for {site}")
    return files


def _quality(f, seconds):
    valid = np.ones(seconds, dtype=bool)
    missing = []
    for group, prefix, labels in QUALITY:
        g = f.get("quality/" + group)
        if g is None and group == "injections":
            missing.extend(labels)
            continue
        if g is None:
            raise ValueError("Missing GWOSC data quality flags")
        names = list(g[prefix + "Shortnames"].asstr()[:])
        mask = g[prefix + "mask"]
        gps = f["meta/GPSstart"][()]
        if mask.attrs.get("Xstart", gps) != gps or mask.attrs.get("Xspacing", 1) != 1:
            raise ValueError("Misaligned GWOSC quality mask")
        bits = mask[:]
        if bits.shape != (seconds,) or bits.dtype.kind not in "iu":
            raise ValueError("Expected one integer quality mask per second")
        for label in labels:
            if label in names:
                valid &= (bits & (1 << names.index(label))) != 0
            elif label == "DATA":
                raise ValueError("Missing DATA quality bit")
            else:
                missing.append(label)
    return valid, missing


def _read(files, origin, stop):
    fs = files[0].fs
    # Gaps are never read by the filter. Only fully valid 32 s frames can enter.
    x = np.empty((stop - origin) * fs, dtype=np.float64)
    valid = np.zeros(stop - origin, dtype=bool)
    records = []
    for item in files:
        left, right = max(item.start, origin), min(item.end, stop)
        if right <= left:
            continue
        a, b = left - item.start, right - item.start
        dest = slice(left - origin, right - origin)
        segment = x[dest.start * fs : dest.stop * fs]
        with h5py.File(item.path, "r") as f:
            good, missing = _quality(f, item.end - item.start)
            f["strain/Strain"].read_direct(segment, np.s_[a * fs : b * fs])
        valid[dest] = good[a:b] & np.isfinite(segment.reshape(-1, fs)).all(axis=1)
        with item.path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256")
        records.append(
            {
                "file": item.path.name,
                "sha256": digest.hexdigest(),
                "read_gps": [left, right],
                "unavailable_flags": missing,
            }
        )
    return x, valid, records


def intervals(mask, origin):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return (edges.reshape(-1, 2) + origin).tolist()


def read_network(detectors, start, duration, exclude, exclude_background):
    files = {site: _files(paths, site) for site, paths in detectors.items()}
    first = max(group[0].start for group in files.values()) + 8
    last = min(group[-1].end for group in files.values()) - 8
    start = first if start is None else start
    duration = (last - start) // 16 * 16 if duration is None else duration
    if (
        not isinstance(start, int)
        or not isinstance(duration, int)
        or duration < 16
        or duration % 16
    ):
        raise ValueError("Use integer GPS seconds and at least one complete 16 s center")
    if start < first or start + duration > last:
        raise ValueError("The requested interval needs 8 s of common data on each side")
    if (duration + 16 + 201) * RATE > np.iinfo(np.int32).max:
        raise ValueError("Time range exceeds the int32 tick grid. Split the search.")
    origin, stop = start - 8, start + duration + 8
    info = {}
    strain = {}
    good = np.ones(stop - origin, dtype=bool)
    for site, group in files.items():
        x, valid, records = _read(group, origin, stop)
        strain[site] = (x, group[0].fs)
        good &= valid
        info[site] = {"fs": group[0].fs, "files": records, "invalid_gps": intervals(~valid, origin)}

    frames = np.array([t for t in range(0, duration, 16) if good[t : t + 32].all()], dtype=np.int32)
    center = origin + frames.astype(np.int64) + 8

    def included(ranges):
        keep = np.ones(len(frames), dtype=bool)
        for left, right in ranges:
            if not left < right:
                raise ValueError("Each exclusion must have increasing GPS endpoints")
            keep &= (center >= right) | (center + 16 <= left)
        return keep

    live = included(exclude)
    noise = live & included(exclude_background)
    if not noise.any():
        raise ValueError("No valid joint 32 s frame remains for PSD estimation")
    return strain, origin, frames, live, noise, info


def condition(x, fs, frames, noise):
    """Estimate the median PSD on eligible centers and weight each FFT."""
    hp = signal.butter(4, 20, fs=fs, btype="highpass", output="sos")
    taper = signal.windows.tukey(fs * 32, 0.25)
    spectra = np.empty((len(frames), BINS), dtype=np.complex128)
    periods = []
    for i, offset in enumerate(frames):
        a = int(offset) * fs
        y = signal.sosfiltfilt(hp, x[a : a + 32 * fs])
        spectra[i] = fft.rfft(y * taper)[LO:HI] / fs
        if noise[i]:
            windows = np.lib.stride_tricks.sliding_window_view(y[8 * fs : 24 * fs], 4 * fs)[
                :: 2 * fs
            ]
            freq, p = signal.periodogram(windows, fs=fs, window="hann", scaling="density")
            periods.append(p[:, : 450 * 4 + 1].copy())
    powers = np.concatenate(periods)
    j = 2 * np.arange(1, (len(powers) - 1) // 2 + 1)
    bias = 1 + np.sum(1 / (j + 1) - 1 / j)
    median = np.median(powers, axis=0, overwrite_input=True) / bias
    psd = np.interp(np.arange(LO, HI) * DF, freq[: len(median)], median)
    if not np.isfinite(psd).all() or np.min(psd) <= 0 or not np.isfinite(spectra).all():
        raise ValueError("Invalid spectrum or non-positive in-band PSD")
    return np.ascontiguousarray((spectra / SCALE) / psd), psd
