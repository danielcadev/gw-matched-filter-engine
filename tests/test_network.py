"""Small hand-checkable detector networks, independent of GWOSC and waveform libraries."""

import numpy as np
import pytest

from gw_mf_engine.network import VERTICES, geometry
from gw_mf_engine.search import _coincide

HIT = [("k", "i4"), ("t", "i4"), ("snr", "f8"), ("chi", "f8"), ("rw", "f8")]
SITES = ("H1", "L1", "V1")


def test_flight_limits():
    windows, meta = geometry(SITES)
    assert meta["light_travel_s"] == pytest.approx(
        {
            "H1-L1": 0.010012846152223926,
            "H1-V1": 0.027287979933844223,
            "L1-V1": 0.026448341016726495,
        },
        rel=1e-13,
        abs=1e-15,
    )
    assert windows.tolist() == [[0, 10, 27], [10, 0, 27], [27, 27, 0]]
    assert geometry(("H1", "L1"))[0][0, 1] == 12
    assert geometry(("H1", "X1"), {"X1": VERTICES["V1"]})[0][0, 1] == 27
    for xyz in (None, [1, 2], [1, 2, np.nan]):
        with pytest.raises(ValueError, match="coordinates"):
            geometry(("H1", "X1"), {"X1": xyz})


@pytest.mark.parametrize(
    "l,v,accepted",
    [
        (10, 27, True),
        (-10, -27, True),
        (0, 27, True),
        (11, 23, False),
        (2, 28, False),
        (-10, 18, False),
    ],
)
def test_each_pair_must_be_causal(l, v, accepted):
    # The last case fits the two H1 windows, but L1 and V1 are 28 ticks apart.
    peaks = {site: np.array([(0, 8192 + dt, 6, 1, 6)], HIT) for site, dt in zip(SITES, (0, l, v))}
    live = np.ones(16, bool)
    pairs, _, _, raw, veto = _coincide(peaks, 1, 0, live, live)
    assert len(raw) == len(veto) == int(accepted)
    assert pairs["raw"]["indices"].shape == (int(accepted), 3)


def test_complete_network_before_clustering_and_veto():
    # The loudest H1/L1 pair lacks a V1 partner. The next one fails the V1 veto.
    t = 8192
    peaks = {
        site: np.array(
            [
                (0, t, 6, 1, 6),
                (1, t + 256, 9, 3.1 if site == "V1" else 1, 7),
                (2, t + (100 if site == "V1" else 1), 12, 1, 12),
            ],
            HIT,
        )
        for site in SITES
    }
    live = np.ones(16, bool)
    _, _, _, raw, veto = _coincide(peaks, 3, 0, live, live)
    assert [r["template"] for r in raw] == [1]
    assert [r["template"] for r in veto] == [0]
    assert not raw[0]["passes_veto"] and veto[0]["passes_veto"]


def test_network_slides_masks_and_inclusive_tail():
    # All sites have a zero-lag peak. Distinct offsets of 0, 1, 2 seconds
    # form one equal-rank background event on slide +1.
    t = 8192
    peaks = {
        site: np.array([(0, tick, 6, 1, 6) for tick in sorted({t, t - i * 1024})], HIT)
        for i, site in enumerate(SITES)
    }
    live = np.ones(16, bool)
    pairs, slides, exposure, _, veto = _coincide(peaks, 1, 0, live, live)
    assert pairs["veto"]["shift"].tolist() == [0, 1]
    assert exposure == 2 * sum(range(2, 16, 2))
    assert slides[201]["seconds"] == 14 and slides[208]["seconds"] == 0
    assert veto[0]["tail"] == 1 and veto[0]["far_per_day"] == 2 * 86400 / exposure
    noise = live.copy()
    noise[6] = False
    _, slides, exposure, _, veto = _coincide(peaks, 1, 0, live, noise)
    assert slides[201]["seconds"] == slides[199]["seconds"] == 11
    assert veto[0]["tail"] == 0 and veto[0]["far_per_day"] == 86400 / exposure
    assert slides[200]["seconds"] == 16
