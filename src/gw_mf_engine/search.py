"""Search a network of interferometers on a common time grid."""

import csv
import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from importlib import import_module
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np

from . import _cpu
from .bank import RATE, ROOTS, load_bank, normalize
from .network import V2_SITES, coincidences, geometry, overlap
from .strain import condition, intervals, read_network

BACKENDS = ("auto", "cpu", "hip", "cuda")
TILE = 1024
SHIFTS = range(-200, 201)


def _columns(sites):
    codes = [site.lower() for site in sites]
    return (
        "template",
        *(f"{code}_gps" for code in codes),
        *("lag_ms" if len(codes) == 2 else f"{a}_{b}_lag_ms" for a, b in combinations(codes, 2)),
        *(f"{code}_snr" for code in codes),
        "network_snr",
        *(f"{code}_chi2r" for code in codes),
        *(f"{code}_reweighted" for code in codes),
        "passes_veto",
        "rank",
        "tail",
        "far_per_day",
    )


@dataclass
class SearchResult:
    """Ranked zero-lag rows and the complete peak and time-slide records."""

    candidates: list[dict]
    raw: list[dict]
    slides: list[dict]
    peaks: dict[str, np.ndarray]
    pairs: dict[str, np.ndarray]
    metadata: dict

    def write(self, directory, *, details=False):
        """Write human-readable tables, optionally including all structured arrays."""
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=False)
        fields = _columns(self.peaks)
        for name, columns in (
            ("candidates", fields),
            ("raw", fields),
            ("slides", self.slides[0].keys()),
        ):
            with (out / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=columns)
                writer.writeheader()
                writer.writerows(getattr(self, name))
        if details:
            for name, records in {**self.peaks, **self.pairs}.items():
                np.save(out / f"{name}.npy", records, allow_pickle=False)
        (out / "summary.json").write_text(
            json.dumps(self.metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )


def _backend(name):
    if name not in BACKENDS:
        raise ValueError(f"backend must be one of {', '.join(BACKENDS)}")
    if name == "cpu":
        return "cpu", _cpu
    for device in ("hip", "cuda") if name == "auto" else (name,):
        try:
            engine = import_module(f"._{device}", __package__)
        except ImportError as exc:
            if name != "auto":
                raise RuntimeError(f"{device.upper()} extension unavailable. {exc}") from exc
            continue
        if engine.available():
            return device, engine
        if name != "auto":
            raise RuntimeError(f"No accessible {device.upper()} device")
    return "cpu", _cpu


def _detector(engine, hybrid, series, bank, frames, live, noise):
    start = perf_counter()
    x, psd = condition(*series, frames, noise)
    times = {"conditioning": perf_counter() - start}
    before = perf_counter()
    psd_hash = hashlib.sha256(psd).hexdigest()
    x_hash = hashlib.sha256(x).hexdigest()
    times["bank_weights"] = perf_counter() - before
    normalized_hashes = []
    parts = []
    for first in range(0, len(bank), TILE):
        before = perf_counter()
        h, cuts, weights = normalize(bank[first : first + TILE], psd)
        normalized_hashes.append(hashlib.sha256(h).hexdigest())
        times["bank_weights"] += perf_counter() - before
        hits, *durations = engine.scan(h, x, ROOTS, cuts, weights, frames * RATE, live, hybrid)
        for name, dt in zip(("plans_upload", "warmup", "scan", "close"), durations):
            times[name] = times.get(name, 0) + dt
        hits["k"] += first
        parts.append(hits)
    peaks = parts[0] if len(parts) == 1 else np.concatenate(parts)
    times["total"] = perf_counter() - start
    return peaks, {
        "seconds": times,
        "peak_count": len(peaks),
        "vetoed": int((peaks["chi"] > 3).sum()),
        "psd_sha256": psd_hash,
        "normalized_tile_sha256": normalized_hashes,
        "weighted_strain_sha256": x_hash,
    }


def _mask(seconds, frames):
    mask = np.zeros(seconds, dtype=bool)
    for t in frames:
        mask[t + 8 : t + 24] = True
    return mask


def _foreground(records, peaks, origin, exposure):
    bg = np.sort(records["rank"][records["shift"] != 0])
    fg = records[records["shift"] == 0]
    tails = len(bg) - bg.searchsorted(fg["rank"], side="left")
    columns = _columns(peaks)
    legacy = tuple(peaks) == V2_SITES
    rows = []
    for pair, count in zip(fg, tails):
        indices = (pair["h_index"], pair["l_index"]) if legacy else pair["indices"]
        hits = [site[i] for site, i in zip(peaks.values(), indices, strict=True)]
        ticks = [int(hit["t"]) for hit in hits]
        snr = [float(hit["snr"]) for hit in hits]
        tail = int(count)
        fields = (
            int(pair["k"]),
            *(origin + t / RATE for t in ticks),
            *((a - b) * 1000 / RATE for a, b in combinations(ticks, 2)),
            *snr,
            math.hypot(*snr),
            *(float(hit["chi"]) for hit in hits),
            *(float(hit["rw"]) for hit in hits),
            all(hit["chi"] <= 3 for hit in hits),
            float(pair["rank"]),
            tail,
            (tail + 1) * 86400.0 / exposure if exposure else None,
        )
        rows.append(dict(zip(columns, fields, strict=True)))
    return rows


def _coincide(peaks, size, origin, live, noise, windows=None):
    if windows is None:
        windows, _ = geometry(peaks)
    raw, veto = coincidences(peaks, size, live, noise, windows)
    pairs = {"raw": raw, "veto": veto}
    counts = {key: np.bincount(data["shift"] + 200, minlength=401) for key, data in pairs.items()}
    slides = []
    for i, shift in enumerate(SHIFTS):
        seconds = overlap(noise, shift, len(peaks)) if shift else int(live.sum())
        slides.append(
            {
                "shift_s": shift,
                "seconds": seconds,
                "raw": int(counts["raw"][i]),
                "veto": int(counts["veto"][i]),
            }
        )
    exposure = sum(s["seconds"] for s in slides if s["shift_s"])
    before = _foreground(raw, peaks, origin, exposure)
    after = _foreground(veto, peaks, origin, exposure)
    return pairs, slides, exposure, before, after


def search(
    h1=None,
    l1=None,
    bank=None,
    *,
    v1=None,
    detectors=None,
    positions=None,
    backend="auto",
    precision="fp64",
    start=None,
    duration=None,
    exclude=(),
    exclude_background=(),
):
    """Search GWOSC files with a bank of frequency-domain templates.

    Supply at least two sites by code in detectors, or use h1, l1 and v1.
    The original search(h1, l1, bank) call retains the v2 coincidence window.
    Additional sites can provide Earth-fixed (x, y, z) metres in positions.
    Each site accepts a path or a sequence of non-overlapping paths. The
    optional GPS start and duration refer to scored 16 s centers. Each needs
    8 s context on either side. Half-open GPS exclusions remove intersecting
    centers from all branches or only from PSD estimation and time slides.
    The auto backend tries HIP, CUDA and CPU in that order. An explicit
    GPU backend requires its extension and a visible device.
    Use precision='hybrid' to enable guarded single-precision screening.
    """
    if precision not in ("fp64", "hybrid"):
        raise ValueError("precision must be fp64 or hybrid")
    begin = perf_counter()
    files_by_site = dict(detectors or {})
    if not all(isinstance(site, str) for site in files_by_site):
        raise ValueError("Detector codes must be strings")
    for site, paths in (("H1", h1), ("L1", l1), ("V1", v1)):
        if paths is not None:
            if site in files_by_site:
                raise ValueError(f"Duplicate detector {site}")
            files_by_site[site] = paths
    if bank is None:
        raise ValueError("Supply a template bank")
    files_by_site = dict(sorted(files_by_site.items()))
    windows, network = geometry(files_by_site, positions)
    selected, engine = _backend(backend)
    after_backend = perf_counter()
    strain, origin, frames, live, noise, files = read_network(
        files_by_site, start, duration, exclude, exclude_background
    )
    samples, fs = next(iter(strain.values()))
    seconds = len(samples) // fs
    read = perf_counter()
    waveforms = load_bank(bank)
    prepared = perf_counter()
    peaks, detector = {}, {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {
            site: pool.submit(
                _detector, engine, precision == "hybrid", series, waveforms, frames, live, noise
            )
            for site, series in strain.items()
        }
        for site, job in jobs.items():
            peaks[site], detector[site] = job.result()
    filtered = perf_counter()
    foreground = _mask(seconds, frames[live])
    background = _mask(seconds, frames[noise])
    pairs, slides, exposure, raw, veto = _coincide(
        peaks, len(waveforms), origin, foreground, background, windows
    )
    done = perf_counter()
    timings = {
        "backend": after_backend - begin,
        "read_mask": read - after_backend,
        "bank": prepared - read,
        "workers": filtered - prepared,
        "post": done - filtered,
        "total": done - begin,
    }
    metadata = {
        "backend": selected,
        "precision": precision,
        "templates": len(waveforms),
        "tick_epoch_gps": origin,
        "tick_rate_hz": RATE,
        "frames": len(frames),
        "requested_gps": [origin + 8, origin + seconds - 8],
        "live_gps": intervals(foreground, origin),
        "background_gps": intervals(background, origin),
        "live_seconds": int(foreground.sum()),
        "slide_seconds": exposure,
        "raw_count": len(raw),
        "candidate_count": len(veto),
        "inputs": files,
        "detectors": detector,
        "seconds": timings,
    }
    if tuple(peaks) != V2_SITES:
        metadata["network"] = network
    return SearchResult(veto, raw, slides, peaks, pairs, metadata)
