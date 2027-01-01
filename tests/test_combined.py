"""CPU tests for combining the two fixed subnetworks on common live time."""

import csv
import json
import subprocess

import numpy as np
import pytest

from gw_mf_engine import search
from gw_mf_engine.bank import BINS
from gw_mf_engine.network import combine
from gw_mf_engine.search import _combined

from .test_network import HIT, SITES
from .test_search import GPS, strain


def test_double_fallback_and_independent_veto():
    # Four separated injections. Only the third can form a post-veto triple.
    peaks = {}
    for site in SITES:
        offset = {"H1": 0, "L1": 7, "V1": 23}[site]
        hits = []
        for k in range(4):
            if site == "V1" and k == 3:
                continue
            dt = 12 if k == 0 and site == "L1" else offset
            chi = 3.1 if k == 1 and site == "V1" else 1
            hits.append((k, 2048 + 3072 * k + dt, 6, chi, 6))
        peaks[site] = np.array(hits, HIT)
    live = np.ones(16, bool)
    pairs, slides, exposure, raw, veto = _combined(peaks, 4, 0, live, live)
    assert exposure == {"HL": 240, "HLV": 112}
    assert len(slides) == 802
    assert {key: len(x) for key, x in pairs.items()} == {
        "HL_raw": 4,
        "HL_veto": 4,
        "HLV_raw": 2,
        "HLV_veto": 1,
    }
    assert [r["template"] for r in veto] == [2, 0, 1, 3]
    assert [r["subnetwork"] for r in veto] == ["HLV", "HL", "HL", "HL"]
    assert raw[0]["template"] == 1 and not raw[0]["passes_veto"]
    assert all(r["passes_veto"] for r in veto)
    assert veto[1]["h1_l1_lag_ms"] == -1000 * 12 / 1024
    assert all(r["v1_gps"] is None for r in veto[1:])


@pytest.mark.parametrize("virgo_slide,winner", [(False, "HLV"), (True, "HL")])
def test_inclusive_tails_and_distinct_exposures(virgo_slide, winner):
    # An equal-score HL slide at +1 s. The same slide forms a triple only
    # if Virgo also contributes at -2 s relative to H1.
    t = 8192
    peaks = {}
    for i, site in enumerate(SITES):
        ticks = [t]
        if i == 1 or (i == 2 and virgo_slide):
            ticks.insert(0, t - i * 1024)
        peaks[site] = np.array([(0, tick, 6, 1, 6) for tick in ticks], HIT)
    live = np.ones(16, bool)
    _, _, _, _, rows = _combined(peaks, 1, 0, live, live)
    (row,) = rows
    assert row["subnetwork"] == winner
    assert row["tail"] == int(virgo_slide)
    assert row["subnetwork_far_per_day"] == (2 * 86400 / 240 if virgo_slide else 86400 / 112)
    assert row["far_per_day"] == 2 * 86400 / 112
    assert row["rank"] == 1 / row["far_per_day"]


def test_merge_uses_local_rates_and_inclusive_cluster_radius():
    def event(t, score, tail, triple=False):
        h = GPS + t / 1024
        row = {"template": 0, "h1_gps": h, "l1_gps": h, "rank": score, "tail": tail}
        if triple:
            return dict(row, v1_gps=h, far_per_day=(1 + tail) * 86400 / 534000)
        return dict(row, lag_ms=0, far_per_day=(1 + tail) * 86400 / 574200)

    # The first triple outranks a louder double. The double at exactly
    # 256 ticks is suppressed. At 257 ticks the other double survives.
    hl = [event(256, 16, 4), event(257 + 512, 7, 1)]
    hlv = [event(0, 8, 0, True), event(512, 9, 0, True), event(1024, 10, 7, True)]
    rows = combine({"HL": hl, "HLV": hlv}, {"HL": 574200, "HLV": 534000})
    assert [r["subnetwork_rank"] for r in rows] == [9, 8, 7]
    assert rows[-1]["far_per_day"] == 4 * 86400 / 574200
    assert rows[-1]["rank"] == 1 / rows[-1]["far_per_day"]
    assert "subnetwork" not in hl[0] and "lag_ms" in hl[-1]


def test_empty_and_missing_exposure():
    both = {"HL": [], "HLV": []}
    assert combine(both, {"HL": 240, "HLV": 112}) == []
    with pytest.raises(ValueError, match="exposure"):
        combine(both, {"HL": 240, "HLV": 0})


def test_combined_requires_exact_network():
    for sites in (SITES[:2], ("H1", "L1", "K1"), (*SITES, "K1")):
        with pytest.raises(ValueError, match="exactly H1, L1 and V1"):
            search(
                detectors=dict.fromkeys(sites, "unused"),
                bank="unused",
                backend="cpu",
                coincidence="combined",
            )
    with pytest.raises(ValueError, match="strict or combined"):
        search(coincidence="unknown", backend="cpu")


@pytest.mark.parametrize("delay,winner", [(23, "HLV"), (100, "HL")])
def test_combined_search_and_csv(tmp_path, delay, winner):
    files = {s: strain(tmp_path, s, delay=dt) for s, dt in zip(SITES, (0, 7, delay))}
    bank = tmp_path / "bank.npy"
    np.save(bank, np.ones((1, BINS), complex))
    out = tmp_path / "combined"
    result = search(detectors=files, bank=bank, coincidence="combined", backend="cpu")
    row = result.candidates[0]
    assert row["subnetwork"] == winner and row["h1_gps"] == GPS + 16
    assert row["v1_gps"] == (GPS + 16 + delay / 1024 if winner == "HLV" else None)
    assert result.metadata["subnetworks"]["HL"]["window_ticks"]["H1-L1"] == 12
    assert result.metadata["subnetworks"]["HLV"]["window_ticks"]["H1-L1"] == 10
    assert result.metadata["far_floor_per_day"] == row["far_per_day"]
    assert len(result.peaks) == 3
    subprocess.run(
        [
            "gw-mf-engine",
            "search",
            "--h1",
            files["H1"],
            "--l1",
            files["L1"],
            "--v1",
            files["V1"],
            "--backend",
            "cpu",
            "--coincidence",
            "combined",
            "--bank",
            bank,
            "--details",
            "--out",
            out,
        ],
        check=True,
        cwd=tmp_path,
    )
    with (out / "candidates.csv").open() as stream:
        assert next(csv.DictReader(stream)) == {
            k: "" if v is None else str(v) for k, v in row.items()
        }
    with (out / "slides.csv").open() as stream:
        shifts = list(csv.DictReader(stream))
    assert len(shifts) == 802 and {r["subnetwork"] for r in shifts} == {"HL", "HLV"}
    assert json.loads((out / "summary.json").read_text())["slide_seconds"] == {
        "HL": 240,
        "HLV": 112,
    }
    for key, data in result.pairs.items():
        np.testing.assert_array_equal(np.load(out / (key + ".npy")), data)
