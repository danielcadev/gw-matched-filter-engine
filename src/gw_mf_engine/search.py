"""Search a network of interferometers on a common time grid."""

import csv
import hashlib
import json
import math
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from importlib import import_module
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np

from . import _cpu
from .bank import RATE, ROOTS, bank_source, normalize
from .network import SUBNETWORKS, V2_SITES, combine, geometry, overlap
from .pycbc_hdf import write_pycbc
from .shards import HIT, ShardResult, bank_identity, read_shards, shard_range, validate_shard
from .strain import condition, intervals, read_network
from .streaming import (
    GROUP,
    discard_pages,
    group_hits,
    save_peaks,
    scratch_dir,
    streamed_coincidences,
)

BACKENDS = ("auto", "cpu", "hip", "cuda")
COINCIDENCE_MODES = ("strict", "combined")
TILE = GROUP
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

    def write(self, directory, *, details=False, pycbc_hdf=False):
        """Write CSV and JSON, with optional NPY details and PyCBC HDF5 triggers."""
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=False)
        fields = _columns(self.peaks)
        if self.metadata.get("coincidence") == "combined":
            fields = ("subnetwork", *fields, "subnetwork_rank", "subnetwork_far_per_day")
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
            for name, hits in self.peaks.items():
                save_peaks(out / f"{name}.npy", hits, self.metadata["templates"])
            for name, records in self.pairs.items():
                np.save(out / f"{name}.npy", records, allow_pickle=False)
        (out / "summary.json").write_text(
            json.dumps(self.metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        if pycbc_hdf:
            write_pycbc(out, self)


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


class _Detector:
    """Keep one site's conditioned strain and accumulate one logical group."""

    def __init__(self, engine, hybrid, series, frames, live, noise, count, chunk, spool):
        start = perf_counter()
        self.engine = engine
        self.x, self.psd = condition(*series, frames, noise)
        self.times = {"conditioning": perf_counter() - start}
        self.args = (self.x, ROOTS, frames * RATE, live, hybrid)
        self.stream = engine.BankStream() if engine is not _cpu and count > chunk else None
        self.count, self.spool = count, spool
        self.pending = None
        self.parts = []
        self.digest = hashlib.sha256()
        self.peak_count = self.vetoed = 0

    def scan(self, first, bank, offset=0):
        start = perf_counter()
        block = None
        if bank is not None:
            block = normalize(bank, self.psd)
            self.digest.update(block[0])
            stop = first + len(bank)
            current = (offset + first, stop == self.count or stop % GROUP == 0)
            self.times["bank_weights"] = self.times.get("bank_weights", 0) + perf_counter() - start
        else:
            current = None

        if self.stream is None:
            h, cuts, weights = block
            x, roots, base, live, hybrid = self.args
            output = self.engine.scan(h, x, roots, cuts, weights, base, live, hybrid)
        else:
            # The first call primes the upload. Each subsequent call filters
            # the previous block while uploading this one. None drains the tail.
            output = self.stream.step(block, *self.args)
            current, self.pending = self.pending, current

        hits, *durations = output
        for name, dt in zip(("plans_upload", "warmup", "scan", "close"), durations, strict=True):
            self.times[name] = self.times.get(name, 0) + dt
        if current is None:
            return
        offset, complete = current
        hits["k"] += offset
        self.parts.append(hits)
        self.peak_count += len(hits)
        if self.peak_count > np.iinfo(np.int32).max:
            raise ValueError("Peak index exceeds int32. Split the observation into shorter spans.")
        self.vetoed += int((hits["chi"] > 3).sum())
        if complete:
            ordered = group_hits(self.parts)
            self.parts.clear()
            if self.spool is None:
                self.hits = ordered
            else:
                self.dtype = ordered.dtype
                ordered.tofile(self.spool)

    def result(self):
        if self.count == 0:
            peaks = np.empty(0, HIT)
        elif self.spool is None:
            peaks = self.hits
        elif self.peak_count:
            self.spool.flush()
            peaks = np.memmap(self.spool, dtype=self.dtype, mode="r", shape=(self.peak_count,))
        else:
            peaks = np.empty(0, self.dtype)
        self.times["total"] = sum(self.times.values())
        return peaks, {
            "seconds": self.times,
            "peak_count": self.peak_count,
            "vetoed": self.vetoed,
            "psd_sha256": hashlib.sha256(self.psd).hexdigest(),
            "normalized_bank_sha256": self.digest.hexdigest(),
            # Preserve the original single-tile fingerprint for v2 replays.
            "normalized_tile_sha256": [self.digest.hexdigest()] if self.count <= GROUP else [],
            "weighted_strain_sha256": hashlib.sha256(self.x).hexdigest(),
        }


def _filter(engine, hybrid, strain, frames, live, noise, bank, chunk, shard):
    read_seconds = 0.0
    with (
        bank_source(bank) as (size, read),
        ExitStack() as stack,
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        if size > np.iinfo(np.int32).max:
            raise ValueError("Template IDs exceed int32")
        lo, hi = shard_range(size, *shard) if shard is not None else (0, size)
        count = hi - lo
        jobs = {}
        for site, series in strain.items():
            spool = (
                stack.enter_context(tempfile.TemporaryFile(dir=scratch_dir()))
                if count > GROUP
                else None
            )
            jobs[site] = pool.submit(
                _Detector, engine, hybrid, series, frames, live, noise, count, chunk, spool
            )
        sites = {site: job.result() for site, job in jobs.items()}

        # Read/synthesize only once for all sites. The next read runs while the
        # workers normalize and scan. Never queue a third input block.
        pending = []
        first = 0
        while first < count:
            stop = min(first + chunk, (first // GROUP + 1) * GROUP, count)
            start = perf_counter()
            wave = read(lo + first, lo + stop)
            read_seconds += perf_counter() - start
            for job in pending:
                job.result()
            pending = [pool.submit(site.scan, first, wave, lo) for site in sites.values()]
            first = stop
        for job in pending:
            job.result()
        drain = [
            pool.submit(site.scan, count, None)
            for site in sites.values()
            if site.stream is not None
        ]
        for job in drain:
            job.result()
        peaks, detector = {}, {}
        for code, site in sites.items():
            peaks[code], detector[code] = site.result()
    return peaks, detector, size, read_seconds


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
    raw, veto = streamed_coincidences(peaks, size, live, noise, windows)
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


def _combined(peaks, size, origin, live, noise):
    """Run both coincidence rules on the same filtered data and live mask."""
    pairs, slides, exposure = {}, [], {}
    raw, veto = {}, {}
    for name, sites in SUBNETWORKS.items():
        subset = {site: peaks[site] for site in sites}
        records, shifts, exposure[name], raw[name], veto[name] = _coincide(
            subset, size, origin, live, noise
        )
        pairs.update({f"{name}_{key}": data for key, data in records.items()})
        slides.extend({"subnetwork": name, **s} for s in shifts)
    return pairs, slides, exposure, combine(raw, exposure), combine(veto, exposure)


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
    coincidence="strict",
    bank_chunk_size=None,
    shard=None,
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
    Set bank_chunk_size to 1..1024 to limit rows per scan. File banks stream
    directly. Larger outputs use temporary disk space for peak arrays.
    Pass shard=(rank, count) with a shared bank path to return a ShardResult.
    Write one directory per rank and call merge_shards on the complete set.
    Use precision='hybrid' to enable guarded single-precision screening.
    The default requires all sites. With H1, L1 and V1, coincidence='combined'
    also accepts H1/L1 doubles on joint live time. Its rank is inverse
    trials-adjusted FAR in days. The original subnetwork scores are retained.
    """
    chunk = TILE if bank_chunk_size is None else bank_chunk_size
    if isinstance(chunk, bool) or not isinstance(chunk, int) or not 1 <= chunk <= GROUP:
        raise ValueError(f"bank_chunk_size must be an integer from 1 to {GROUP}")
    if precision not in ("fp64", "hybrid"):
        raise ValueError("precision must be fp64 or hybrid")
    if coincidence not in COINCIDENCE_MODES:
        raise ValueError("coincidence must be strict or combined")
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
    if shard is not None:
        validate_shard(shard)
        identity = bank_identity(bank)
    files_by_site = dict(sorted(files_by_site.items()))
    if coincidence == "combined" and tuple(files_by_site) != SUBNETWORKS["HLV"]:
        raise ValueError("Combined coincidence requires exactly H1, L1 and V1")
    windows, network = geometry(files_by_site, positions)
    selected, engine = _backend(backend)
    after_backend = perf_counter()
    strain, origin, frames, live, noise, files = read_network(
        files_by_site, start, duration, exclude, exclude_background
    )
    samples, fs = next(iter(strain.values()))
    seconds = len(samples) // fs
    del samples
    read = perf_counter()
    peaks, detector, count, bank_seconds = _filter(
        engine, precision == "hybrid", strain, frames, live, noise, bank, chunk, shard
    )
    del strain
    filtered = perf_counter()
    foreground = _mask(seconds, frames[live])
    background = _mask(seconds, frames[noise])
    timings = {
        "backend": after_backend - begin,
        "read_mask": read - after_backend,
        "bank": bank_seconds,
        "workers": filtered - read - bank_seconds,
        "total": filtered - begin,
    }
    metadata = {
        "backend": selected,
        "precision": precision,
        "templates": count,
        "bank_chunk_size": chunk,
        "tick_epoch_gps": origin,
        "tick_rate_hz": RATE,
        "frames": len(frames),
        "requested_gps": [origin + 8, origin + seconds - 8],
        "live_gps": intervals(foreground, origin),
        "background_gps": intervals(background, origin),
        "live_seconds": int(foreground.sum()),
        "inputs": files,
    }
    if coincidence == "combined":
        metadata["coincidence"] = "combined"
        metadata["subnetworks"] = {"HL": geometry(V2_SITES)[1], "HLV": network}
    elif tuple(peaks) != V2_SITES:
        metadata["network"] = network

    if shard is not None:
        if identity != bank_identity(bank):
            raise ValueError("Bank changed during filtering")
        first, stop = shard_range(count, *shard)
        metadata["bank"] = identity
        metadata["shard"] = {
            "format": 1,
            "rank": shard[0],
            "count": shard[1],
            "first": first,
            "stop": stop,
            "bank_chunk_size": metadata.pop("bank_chunk_size"),
            "detectors": detector,
            "seconds": timings,
        }
        return ShardResult(peaks, metadata)

    metadata.update(detectors=detector, seconds=timings)
    return _finish(peaks, metadata, foreground, background, windows, begin, filtered)


def merge_shards(directories):
    """Run all coincidences and slides once, using a complete set of saved shards."""
    begin = perf_counter()
    peaks, meta, windows = read_shards(directories)
    origin = meta["tick_epoch_gps"]
    seconds = meta["requested_gps"][1] + 8 - origin

    def mask(intervals):
        result = np.zeros(seconds, dtype=bool)
        for a, b in intervals:
            if not origin <= a < b <= origin + seconds:
                raise ValueError("Invalid shard time interval")
            result[a - origin : b - origin] = True
        return result

    foreground = mask(meta["live_gps"])
    background = mask(meta["background_gps"])
    loaded = perf_counter()
    meta["seconds"] = {"read_shards": loaded - begin}
    return _finish(peaks, meta, foreground, background, windows, begin, loaded)


def _finish(peaks, metadata, foreground, background, windows, begin, filtered):
    args = peaks, metadata["templates"], metadata["tick_epoch_gps"], foreground, background
    if metadata.get("coincidence") == "combined":
        pairs, slides, exposure, raw, veto = _combined(*args)
        metadata["rank"] = "inverse_far_days"
        metadata["far_trials"] = 2
        metadata["far_floor_per_day"] = 2 * 86400.0 / min(exposure.values())
    else:
        pairs, slides, exposure, raw, veto = _coincide(*args, windows)
    for hits in peaks.values():
        discard_pages(hits)
    done = perf_counter()
    metadata["seconds"].update(post=done - filtered, total=done - begin)
    metadata.update(slide_seconds=exposure, raw_count=len(raw), candidate_count=len(veto))
    return SearchResult(veto, raw, slides, peaks, pairs, metadata)
