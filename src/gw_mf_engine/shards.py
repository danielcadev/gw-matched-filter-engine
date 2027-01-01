"""Disjoint bank ranges and lossless, bounded-memory peak exchange between ranks."""

import hashlib
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .bank import RATE
from .network import VERTICES, geometry
from .streaming import GROUP, group_hits, peak_groups, save_peaks, scratch_dir

HIT = np.dtype([("k", "i4"), ("t", "i4"), ("snr", "f8"), ("chi", "f8"), ("rw", "f8")])


def validate_shard(shard):
    if not isinstance(shard, tuple) or len(shard) != 2:
        raise ValueError("Use shard=(rank, count)")
    rank, count = shard
    if type(rank) is not int or type(count) is not int or not 0 <= rank < count:
        raise ValueError("Use zero-based shard k/N with 0 <= k < N")
    return rank, count


def shard_range(size, rank, count):
    """Give the first size % count ranks one extra row."""
    width, extra = divmod(size, count)
    first = rank * width + min(rank, extra)
    return first, first + width + (rank < extra)


def bank_identity(bank):
    # All ranks share an immutable bank. Reading an entire multi-GB NPY file
    # on every rank just to identify it would defeat range-based I/O.
    if not isinstance(bank, (str, Path)):
        raise TypeError("Sharding requires a shared bank file")
    path = Path(bank)
    stat = path.stat()
    return {
        "file": path.name,
        "inode": stat.st_ino,
        "bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


@dataclass
class ShardResult:
    """Global template IDs, before any clustering or estimation of FAR."""

    peaks: dict[str, np.ndarray]
    metadata: dict

    def write(self, directory):
        """Write the completion manifest only after every peak file is closed."""
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=False)
        part = self.metadata["shard"]
        checksums = {}
        for site, hits in self.peaks.items():
            digest = hashlib.sha256()
            save_peaks(out / f"{site}.npy", hits, part["stop"], start=part["first"], digest=digest)
            checksums[site] = digest.hexdigest()
        manifest = {**self.metadata, "shard": {**part, "peaks_sha256": checksums}}
        (out / "shard.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )


def _join_site(parts, site, total):
    """Reassemble (global group, frame, template, tick) order, one group at a time."""
    if total > np.iinfo(np.int32).max:
        raise ValueError("Peak index exceeds int32. Split the observation into shorter spans.")
    pending = []
    with tempfile.TemporaryFile(dir=scratch_dir()) as spool:
        for path, part in parts:
            first, stop = part["first"], part["stop"]
            hits = np.load(path / f"{site}.npy", mmap_mode="r", allow_pickle=False)
            expected = part["detectors"][site]["peak_count"]
            if hits.dtype != HIT or hits.shape != (expected,):
                raise ValueError(f"Invalid peak array for {site} in {path}")
            digest = hashlib.sha256()
            for _, block in peak_groups(hits, stop, start=first):
                end = min(first + GROUP, stop)
                digest.update(block)
                ids = block["k"]
                if len(ids) and (ids.min() < first or ids.max() >= end):
                    raise ValueError(f"Peak outside shard range for {site} in {path}")
                # A rank's local group can straddle one global 1024-row boundary.
                boundary = (first // GROUP + 1) * GROUP
                if end >= boundary:
                    pending.append(block[ids < boundary] if end > boundary else block)
                    group_hits(pending).tofile(spool)
                    pending.clear()
                if end > boundary:
                    pending.append(block[ids >= boundary])
                elif end < boundary:
                    pending.append(block.copy())
                first = end
            if digest.hexdigest() != part["peaks_sha256"][site]:
                raise ValueError(f"Peak checksum mismatch for {site} in {path}")
        if pending:
            group_hits(pending).tofile(spool)
        if spool.tell() != total * HIT.itemsize:
            raise ValueError(f"Incomplete peak data for {site}")
        if not total:
            return np.empty(0, HIT)
        spool.flush()
        return np.memmap(spool, dtype=HIT, mode="r", shape=(total,))


def read_shards(directories):
    """Validate the complete rank set and shared inputs before matching."""
    common = None
    parts = []
    for path in map(Path, directories):
        meta = json.loads((path / "shard.json").read_text(encoding="utf-8"))
        part = meta.pop("shard")
        if common is None:
            common = meta
        if meta != common or part["format"] != 1 or meta["tick_rate_hz"] != RATE:
            raise ValueError("Incompatible shard inputs or search settings")
        validate_shard((part["rank"], part["count"]))
        parts.append((path, part))
    if not parts:
        raise ValueError("Supply at least one shard")
    parts.sort(key=lambda item: item[1]["rank"])
    for rank, (_, part) in enumerate(parts):
        if part["count"] != len(parts) or part["rank"] != rank:
            raise ValueError("Missing or duplicate shard")
        if (part["first"], part["stop"]) != shard_range(common["templates"], rank, len(parts)):
            raise ValueError("Invalid shard range")

    sites = sorted(common["inputs"])
    positions = common.get("network", {}).get("positions_m", {})
    windows, _ = geometry(sites, {s: xyz for s, xyz in positions.items() if s not in VERTICES})
    peaks, detectors = {}, {}
    for site in sites:
        rows = [p["detectors"][site] for _, p in parts]
        info = {}
        for key in ("psd_sha256", "weighted_strain_sha256"):
            if any(r[key] != rows[0][key] for r in rows):
                raise ValueError(f"Incompatible {site} conditioning")
            info[key] = rows[0][key]
        for key in ("peak_count", "vetoed"):
            info[key] = sum(r[key] for r in rows)
        info["normalized_shard_sha256"] = [r["normalized_bank_sha256"] for r in rows]
        detectors[site] = info
        peaks[site] = _join_site(parts, site, info["peak_count"])
    caps = [part["bank_chunk_size"] for _, part in parts]
    if len(set(caps)) == 1:
        common["bank_chunk_size"] = caps[0]
    else:
        common["shard_chunk_sizes"] = caps
    common.update(detectors=detectors, shard_count=len(parts))
    return peaks, common, windows
