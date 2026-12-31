"""Filter checks with known Fourier sums and explicit decision boundaries."""

import numpy as np
import pytest

from gw_mf_engine import _cpu
from gw_mf_engine.bank import BINS, HI, LO, ROOTS, normalize
from gw_mf_engine.search import _backend, _coincide

F = np.arange(LO, HI)


def prepared(k=3):
    bank = np.ones((k, BINS), complex)
    h, cuts, weights = normalize(bank, np.ones(BINS))
    return h, cuts, weights


def impulse(tick, snr):
    return snr * ROOTS[-F * tick % len(ROOTS)] / BINS


def run(engine, data, hybrid, k=3):
    h, cuts, weights = prepared(k)
    x = np.ascontiguousarray(data[None, :] / h[0, :BINS])
    return engine.scan(
        h, x, ROOTS, cuts, weights, np.array([0], np.int32), np.array([True]), hybrid
    )[0]


@pytest.mark.parametrize("hybrid", [False, True])
def test_cutoff_snr_and_veto(hybrid):
    for rho in [3.989, 3.999999, 4.000001, 9.25]:
        hits = run(_cpu, impulse(16015, rho), hybrid)
        assert len(hits) == (3 if rho >= 4 else 0)
        np.testing.assert_array_equal(hits["t"], np.full(len(hits), 16015))
        np.testing.assert_allclose(hits["snr"], rho, rtol=2e-11, atol=2e-10)
        assert (hits["chi"] < 1e-15).all()
    unbalanced = impulse(16015, 8)
    unbalanced[BINS // 8 :] = 0
    hits = run(_cpu, 8 * unbalanced, hybrid)
    assert len(hits) == 3
    assert (hits["chi"] > 3).all()
    np.testing.assert_allclose(hits["rw"], hits["snr"] * ((1 + hits["chi"] ** 3) / 2) ** (-1 / 6))


def test_center_and_distance_order():
    for t, accepted in [(8191, False), (8192, True), (24575, True), (24576, False)]:
        hits = run(_cpu, impulse(t, 5), False, k=1)
        assert len(hits) == int(accepted)
    # A louder competitor outside the center suppresses a peak inside it.
    assert not len(run(_cpu, impulse(8170, 8) + impulse(8230, 6), False))
    hits = run(_cpu, impulse(15000, 8) + impulse(15103, 6), False, k=1)
    assert hits["t"].tolist() == [15000, 15103]


@pytest.mark.gpu
@pytest.mark.parametrize("hybrid", [False, True])
def test_gpu_peaks_and_dense_fallback(hybrid, gpu_backend):
    gpu = _backend(gpu_backend)[1]
    rng = np.random.default_rng(558)
    # The second spectrum produces more than 64 possible peaks in one row.
    dense = (rng.normal(size=BINS) + 1j * rng.normal(size=BINS)) * 1.65 / np.sqrt(BINS)
    for x in (impulse(11002, 4.000001), dense, impulse(11002, 3.999999)):
        cpu = run(_cpu, x, False)
        actual = run(gpu, x, hybrid)
        if x is dense:
            assert len(cpu) > 3 * 64
        for field in ("k", "t"):
            np.testing.assert_array_equal(actual[field], cpu[field])
        for field in ("snr", "rw", "chi"):
            tol = (1e-8, 1e-9) if field == "chi" else (2e-10, 2e-11)
            np.testing.assert_allclose(actual[field], cpu[field], atol=tol[0], rtol=tol[1])
        np.testing.assert_array_equal(actual["chi"] > 3, cpu["chi"] > 3)


def test_coincidence_cluster_and_inclusive_tail():
    dtype = run(_cpu, impulse(11002, 5), False, k=1).dtype
    t = 9 * 1024
    h = np.array([(0, t, 6, 3, 5), (1, t + 256, 9, 3.1, 7), (2, t + 600, 7, 1, 7)], dtype)
    l = np.array(
        [
            (0, t + 12, 6, 1, 6),
            (0, t + 1024, 6, 1, 6),
            (1, t + 256, 9, 1, 9),
            (2, t + 613, 7, 1, 7),
        ],
        dtype,
    )
    live = np.ones(16, bool)
    peaks = {"H1": h, "L1": l}
    pairs, slides, exposure, raw, veto = _coincide(peaks, 3, 0, live, live)
    assert [r["template"] for r in raw] == [1]
    assert [r["template"] for r in veto] == [0]
    assert not raw[0]["passes_veto"] and veto[0]["passes_veto"]
    assert exposure == 16 * 15 and len(slides) == 401
    assert pairs["veto"]["shift"].tolist() == [-1, 0]
    assert veto[0]["tail"] == 1 and veto[0]["far_per_day"] == 2 * 86400 / exposure
    live[10] = False
    assert _coincide(peaks, 3, 0, live, live)[4][0]["tail"] == 0
