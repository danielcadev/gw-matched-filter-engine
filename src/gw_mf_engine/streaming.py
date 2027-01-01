"""Preserve native peak order and cluster once across the complete bank."""

import mmap
import os
import tempfile
from bisect import bisect_left
from pathlib import Path

import numpy as np

from .bank import RATE
from .network import _cluster, coincidences, pair_dtype

# This logical group defines the on-disk order, independently of the scan size.
GROUP = 1024


def scratch_dir():
    # /tmp is often a RAM filesystem. A caller can select a local disk explicitly.
    return os.environ.get("TMPDIR") or "."


def group_hits(parts):
    if len(parts) == 1:
        return parts[0]
    hits = np.concatenate(parts)
    # Scans emit (frame, template, tick). Merge contiguous template ranges stably.
    frame = (hits["t"] - 8 * RATE) // (16 * RATE)
    return hits[np.argsort(frame, kind="stable")]


def discard_pages(hits):
    if isinstance(hits, np.memmap) and hasattr(mmap, "MADV_DONTNEED"):
        hits._mmap.madvise(mmap.MADV_DONTNEED)


def peak_groups(hits, size, *, start=0):
    """Return each logical group's first index and peaks without a bank-wide sort."""
    left = 0
    for first in range(start, size, GROUP):
        # Template IDs restart for each frame, but the group ID is monotone.
        right = bisect_left(hits["k"], first + GROUP, left)
        yield left, hits[left:right]
        discard_pages(hits)
        left = right


def save_peaks(path, hits, size, *, start=0, digest=None):
    if not isinstance(hits, np.memmap):
        if digest is not None:
            digest.update(hits)
        np.save(path, hits, allow_pickle=False)
        return
    with path.open("wb") as f:
        np.lib.format.write_array_header_1_0(f, np.lib.format.header_data_from_array_1_0(hits))
        for _, group in peak_groups(hits, size, start=start):
            if digest is not None:
                digest.update(group)
            group.tofile(f)


def _one_slide(path, dtype):
    """Retain at most one contender per exact reference tick before clustering."""
    best = None
    batch = 65536
    with path.open("rb") as file:
        while len(block := np.fromfile(file, dtype=dtype, count=batch)):
            rows = block if best is None else np.concatenate((best, block))
            if len(block) < batch:
                best = rows
                break
            # Equal reference ticks have identical conflicts. A weaker match at a
            # *different* tick may still win, even if a local cluster rejects it.
            ticks = rows["ticks"]
            order = np.lexsort((*ticks.T[:0:-1], rows["k"], -rows["rank"], ticks[:, 0]))
            unique = np.r_[True, np.diff(ticks[order, 0]) != 0]
            best = rows[order[unique]]
    return _cluster(best, best["rank"])


def streamed_coincidences(peaks, size, live, noise, windows):
    """Match disjoint template groups, then rank complete shifts in order."""
    if size <= GROUP:
        return coincidences(peaks, size, live, noise, windows)
    groups = [peak_groups(hits, size) for hits in peaks.values()]
    dtype = pair_dtype(len(peaks))
    shifts = [set(), set()]
    with tempfile.TemporaryDirectory(dir=scratch_dir(), prefix=".gw-mf-") as tmp:
        root = Path(tmp)
        for first, group in enumerate(zip(*groups, strict=True)):
            offset = first * GROUP
            starts, hits = zip(*group, strict=True)
            local = {}
            for site, data in zip(peaks, hits, strict=True):
                block = np.array(data, copy=True)
                block["k"] -= offset
                local[site] = block
            streams = coincidences(
                local, min(GROUP, size - offset), live, noise, windows, cluster=False
            )
            for branch, data in enumerate(streams):
                if not len(data):
                    continue
                rows = data.view(dtype)
                rows["k"] += offset
                rows["indices"] += starts
                if len(peaks) > 2:
                    rows = rows[np.argsort(rows["shift"], kind="stable")]
                boundaries = np.flatnonzero(np.diff(rows["shift"])) + 1
                for part in np.split(rows, boundaries):
                    shift = int(part["shift"][0])
                    shifts[branch].add(shift)
                    with (root / f"{branch}-{shift}").open("ab") as file:
                        part.tofile(file)
        result = []
        for branch, ids in enumerate(shifts):
            kept = [_one_slide(root / f"{branch}-{s}", dtype) for s in sorted(ids)]
            # Restore the historical named fields for H1/L1 pairs.
            records = np.concatenate(kept) if kept else np.empty(0, dtype)
            result.append(records.view(streams[branch].dtype))
        return tuple(result)
