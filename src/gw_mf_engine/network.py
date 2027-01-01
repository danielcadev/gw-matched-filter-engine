"""Site geometry, coincidences and subnetwork ranking on the 1,024 Hz grid."""

import math
import re
from itertools import combinations

import numpy as np

from . import _cpu
from .bank import RATE

# Earth-fixed vertex coordinates in metres, from LALSuite's lal.CachedDetectors.
VERTICES = {
    "H1": (-2161414.92636, -3834695.17889, 4600350.22664),
    "H2": (-2161414.92636, -3834695.17889, 4600350.22664),
    "L1": (-74276.0447238, -5496283.71971, 3224257.01744),
    "V1": (4546374.099, 842989.697626, 4378576.96241),
    "K1": (-3777336.024, 3484898.411, 3765313.697),
    "G1": (3856309.94926, 666598.956317, 5019641.41725),
    "I1": (1348971.15479, 5857428.26577, 2127569.25209),
    "T1": (-3946408.99111, 3366259.02802, 3699150.69233),
}
C = 299_792_458
V2_SITES = ("H1", "L1")
SUBNETWORKS = {"HL": V2_SITES, "HLV": (*V2_SITES, "V1")}


def geometry(sites, positions=None):
    """Return inclusive tick limits and the physical baselines used to derive them."""
    sites = tuple(sites)
    if len(sites) < 2 or len(set(sites)) != len(sites):
        raise ValueError("Supply at least two distinct detectors")
    positions = positions or {}
    if set(positions) - set(sites) or set(positions) & VERTICES.keys():
        raise ValueError("Provide positions only for additional detectors in this search")
    vertices = {}
    for site in sites:
        if not re.fullmatch(r"[A-Z][A-Z0-9]*[0-9]", site):
            raise ValueError(f"Invalid detector code {site!r}")
        xyz = np.asarray(positions.get(site, VERTICES.get(site)), dtype=float)
        if xyz.shape != (3,) or not np.isfinite(xyz).all():
            raise ValueError(f"Supply three finite Earth-fixed coordinates in metres for {site}")
        vertices[site] = xyz.tolist()

    windows = np.zeros((len(sites), len(sites)), dtype=np.int32)
    travel, limits = {}, {}
    for i, j in combinations(range(len(sites)), 2):
        a, b = sites[i], sites[j]
        seconds = math.dist(vertices[a], vertices[b]) / C
        if seconds >= 0.5:
            raise ValueError("Light travel time must be less than half the one-second slide step")
        # The original H1/L1 analysis includes a measurement allowance.
        limit = 12 if sites == V2_SITES else math.floor(seconds * RATE)
        windows[i, j] = windows[j, i] = limit
        travel[f"{a}-{b}"] = seconds
        limits[f"{a}-{b}"] = limit
    return windows, {
        "sites": list(sites),
        "positions_m": vertices,
        "light_travel_s": travel,
        "window_ticks": limits,
        "slide_multipliers": {site: i for i, site in enumerate(sites)},
    }


def overlap(noise, shift, n):
    """Intersect the n shifted masks without wrapping. Both signs have equal exposure."""
    step = abs(shift)
    width = len(noise) - (n - 1) * step
    if width <= 0:
        return 0
    valid = noise[:width].copy()
    for i in range(1, n):
        valid &= noise[i * step : i * step + width]
    return int(valid.sum())


def _keep_separated(ordered):
    """Keep the best remaining reference time within 256 ticks on each slide."""
    kept = []
    previous = None
    for i, shift, tick in ordered:
        if shift != previous:
            cells = {}
            previous = shift
        t = int(tick)
        cell = t // 256
        if any(j in cells and abs(t - cells[j]) <= 256 for j in (cell - 1, cell, cell + 1)):
            continue
        cells[cell] = t
        kept.append(i)
    return kept


def _cluster(records, score):
    """Greedy clustering per shift. Ties favor template, then site times."""
    ticks = records["ticks"]
    order = np.lexsort((*ticks.T[::-1], records["k"], -score, records["shift"]))
    kept = _keep_separated(zip(order, records["shift"][order], ticks[order, 0]))
    result = records[kept]
    result["rank"] = score[kept]
    return result


def combine(rows, exposure):
    """Merge independently calibrated HL and HLV foregrounds of one branch.

    Both searches use the same live time. Allow each half the false-alarm
    budget and compare at the coarser background resolution. Equal rates
    favor a triple, then the original ordering within the winning network.
    """
    seconds = min(exposure[key] for key in SUBNETWORKS)
    if seconds <= 0:
        raise ValueError("Both subnetworks need positive time-slide exposure")
    floor = 86400.0 / seconds
    merged = []
    for name in SUBNETWORKS:
        for event in rows[name]:
            local = event["far_per_day"]
            far = 2 * max(local, floor)
            row = dict(
                event,
                subnetwork=name,
                subnetwork_rank=event["rank"],
                subnetwork_far_per_day=local,
                far_per_day=far,
                rank=1 / far,
            )
            if name == "HL":
                row["h1_l1_lag_ms"] = row.pop("lag_ms")
                for field in (
                    "h1_v1_lag_ms",
                    "l1_v1_lag_ms",
                    "v1_gps",
                    "v1_snr",
                    "v1_chi2r",
                    "v1_reweighted",
                ):
                    row[field] = None
            merged.append(row)

    merged.sort(
        key=lambda r: (
            r["far_per_day"],
            r["subnetwork"] != "HLV",
            -r["subnetwork_rank"],
            r["template"],
            r["h1_gps"],
            r["l1_gps"],
            r["v1_gps"],
        )
    )
    kept = _keep_separated((i, 0, round(r["h1_gps"] * RATE)) for i, r in enumerate(merged))
    return [merged[i] for i in kept]


def pair_dtype(n):
    return np.dtype(
        [
            ("shift", "i4"),
            ("k", "i4"),
            ("ticks", "i4", n),
            ("rank", "f8"),
            ("indices", "i4", n),
        ]
    )


def coincidences(peaks, size, live, noise, windows, *, cluster=True):
    """Match one peak per site before clustering the raw and veto branches."""
    n = len(peaks)
    dtype = pair_dtype(n)
    if n == 2:
        raw, veto = _cpu.coincidences(
            *peaks.values(), size, live, noise, int(windows[0, 1]), cluster
        )
        if tuple(peaks) == V2_SITES:
            return raw, veto
        # The native pair has two adjacent tick fields and two adjacent index fields.
        return raw.view(dtype), veto.view(dtype)

    matches = _cpu.network_indices(list(peaks.values()), size, live, noise, windows)
    records = np.empty(len(matches), dtype=dtype)
    records["shift"] = matches[:, 0]
    records["indices"] = matches[:, 1:]
    raw = np.zeros(len(matches))
    weighted = np.zeros(len(matches))
    passed = np.ones(len(matches), dtype=bool)
    for i, site in enumerate(peaks.values()):
        hits = site[matches[:, i + 1]]
        if i == 0:
            records["k"] = hits["k"]
        records["ticks"][:, i] = hits["t"]
        raw = np.hypot(raw, hits["snr"])
        weighted = np.hypot(weighted, hits["rw"])
        passed &= hits["chi"] <= 3
    if cluster:
        return _cluster(records, raw), _cluster(records[passed], weighted[passed])
    records["rank"] = raw
    veto = records[passed]
    veto["rank"] = weighted[passed]
    return records, veto
