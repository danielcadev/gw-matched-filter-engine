"""PyCBC merged single-detector triggers and zero-lag foreground tables."""

from collections import defaultdict
from itertools import pairwise

import h5py
import numpy as np

from .bank import BANDS
from .streaming import GROUP, peak_groups


def _singles(out, site, peaks, meta, rows, foreground):
    # PyCBC expects contiguous templates and region references, independently
    # of the frame-major scan order within each logical group.
    size = meta["templates"]
    ids = np.full(len(rows), -1, dtype=np.int64)
    arrivals = np.full(len(rows), -1.0)
    wanted = defaultdict(list)
    for i, row in enumerate(rows):
        time = row[f"{site.lower()}_gps"]
        if time is not None:  # A combined HL double has no Virgo trigger.
            arrivals[i] = time
            wanted[row["template"] // GROUP].append(i)

    with h5py.File(out / f"{site}-triggers.hdf", "x") as f:
        group = f.create_group(site)
        starts, ends = np.asarray(meta["live_gps"], dtype=np.int64).reshape(-1, 2).T
        group["search/start_time"] = starts
        group["search/end_time"] = ends
        group.create_dataset("template_boundaries", (size,), dtype=np.int64)
        for name in ("end_time", "snr", "chisq", "chisq_dof", "template_id"):
            dtype = np.int32 if name in ("chisq_dof", "template_id") else np.float64
            group.create_dataset(name, (len(peaks),), dtype=dtype)
            group.create_dataset(f"{name}_template", (size,), dtype=h5py.regionref_dtype)

        for j, (left, unsorted) in enumerate(peak_groups(peaks, size)):
            first, stop = j * GROUP, min((j + 1) * GROUP, size)
            hits = unsorted[np.lexsort((unsorted["t"], unsorted["k"]))]
            bounds = np.searchsorted(hits["k"], np.arange(first, stop + 1))
            times = meta["tick_epoch_gps"] + hits["t"] / meta["tick_rate_hz"]
            group["template_boundaries"][first:stop] = left + bounds[:-1]
            columns = {
                "end_time": times,
                "snr": hits["snr"],
                # PyCBC stores the raw chi-square and the number of frequency bins.
                "chisq": hits["chi"] * (2 * BANDS - 2),
                "chisq_dof": np.full(len(hits), BANDS, dtype=np.int32),
                "template_id": hits["k"],
            }
            for name, values in columns.items():
                ds = group[name]
                ds[left : left + len(hits)] = values
                refs = [ds.regionref[a:b] for a, b in pairwise(left + bounds)]
                group[f"{name}_template"][first:stop] = refs

            for i in wanted[j]:
                k = rows[i]["template"]
                lo, hi = bounds[k - first : k - first + 2]
                index = lo + np.searchsorted(times[lo:hi], arrivals[i])
                if index >= hi or times[index] != arrivals[i]:
                    raise ValueError(
                        f"Missing {site} trigger for template {k} at GPS {arrivals[i]}"
                    )
                ids[i] = left + index
    foreground[f"{site}/trigger_id"] = ids
    foreground[f"{site}/time"] = arrivals


def write_pycbc(out, result):
    """Export all single-site peaks and the clustered, post-veto foreground."""
    rows, meta = result.candidates, result.metadata
    # ForegroundTriggers indexes row zero for missing sites, even for masked rows.
    sites = [site for site, peaks in result.peaks.items() if len(peaks) or not rows]
    with h5py.File(out / "coincidences.hdf", "x") as f:
        f.attrs["ifos"] = " ".join(sites)
        f.attrs["num_of_ifos"] = len(sites)
        f.attrs["foreground_time"] = meta["live_seconds"]
        f.attrs["coincidence"] = meta.get("coincidence", "strict")
        fg = f.create_group("foreground")
        fg["template_id"] = np.asarray([r["template"] for r in rows], dtype=np.int32)
        fg["timeslide_id"] = np.zeros(len(rows), dtype=np.int32)
        fg["stat"] = np.asarray([r["rank"] for r in rows], dtype=float)
        fg["network_snr"] = np.asarray([r["network_snr"] for r in rows], dtype=float)
        if meta.get("coincidence") == "combined":
            fg["subnetwork"] = np.asarray([r["subnetwork"] for r in rows], dtype="S3")
        far = np.asarray([r["far_per_day"] for r in rows], dtype=float)
        fg["far_per_day"] = far
        fg["ifar"] = 1.0 / (365.25 * far)
        fg["ifar"].attrs["units"] = "yr"
        for site, peaks in result.peaks.items():
            _singles(out, site, peaks, meta, rows, fg)
