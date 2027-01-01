"""Bank partitions must preserve every record, including background and indices."""

import json
import subprocess

import h5py
import numpy as np
import pytest

from gw_mf_engine import load_bank, search
from gw_mf_engine.bank import BINS, HI, LO, RATE
from gw_mf_engine.network import _cluster, coincidences, geometry, pair_dtype
from gw_mf_engine.streaming import _one_slide, streamed_coincidences

from .test_network import HIT, SITES
from .test_search import strain


def assert_same(a, b):
    for site, expected in a.peaks.items():
        np.testing.assert_array_equal(b.peaks[site], expected)
        for key in ("normalized_bank_sha256", "peak_count", "vetoed"):
            assert a.metadata["detectors"][site][key] == b.metadata["detectors"][site][key]
    for name, expected in a.pairs.items():
        np.testing.assert_array_equal(b.pairs[name], expected)
    assert a.raw == b.raw
    assert a.candidates == b.candidates
    assert a.slides == b.slides
    assert a.metadata["slide_seconds"] == b.metadata["slide_seconds"]


@pytest.fixture
def network(tmp_path):
    # Two successive frame centers, with a nontrivial template ID and a tie.
    pytest.importorskip("lalsimulation")
    bank = tmp_path / "bank.hdf"
    with h5py.File(bank, "w") as f:
        f["mass1"] = [40.0, 33.0, 29.0, 35.0, 28.0, 36.0, 28.0]
        f["mass2"] = [35.0, 21.0, 23.0, 18.0, 22.0, 20.0, 22.0]
        f["spin1z"] = [0.0, 0.0, 0.2, 0.0, -0.1, 0.0, -0.1]
        f["spin2z"] = [0.0, 0.0, 0.0, 0.1, 0.32, 0.0, 0.32]
        f["f_lower"] = np.full(7, 30.0)
        f["approximant"] = np.array([b"IMRPhenomD"] * 7)
        f.attrs["parameters"] = list(f)
    rows = load_bank(bank)
    np.save(tmp_path / "bank.npy", rows)
    spec = np.zeros(32 * 4096 // 2 + 1, complex)
    spec[LO:HI] = rows[4]
    wave = np.fft.fftshift(np.fft.irfft(spec))
    wave *= 20e-21 / np.linalg.norm(wave)
    signal = np.zeros(48 * 4096)
    signal[8 * 4096 : 40 * 4096] = wave
    signal += np.roll(signal, 16 * 4096)
    return {
        s: strain(tmp_path, s, seconds=48, delay=t, wave=signal)
        for s, t in zip(SITES, (0, 7, 23), strict=True)
    }


@pytest.mark.parametrize("mode,precision", [("strict", "fp64"), ("combined", "hybrid")])
def test_partition_exact(network, tmp_path, mode, precision):
    args = {"detectors": network, "backend": "cpu", "coincidence": mode, "precision": precision}
    full = search(bank=tmp_path / "bank.npy", **args)
    assert full.candidates and full.candidates[0]["template"] == 4
    assert all((p["t"] > 24 * RATE).any() for p in full.peaks.values())
    for name, step in (("bank.npy", 3), ("bank.hdf", 2), ("bank.hdf", 1)):
        assert_same(full, search(bank=tmp_path / name, bank_chunk_size=step, **args))


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["fp64", "hybrid"])
def test_gpu_pipeline_exact(network, tmp_path, gpu_backend, precision):
    args = {
        "detectors": network,
        "backend": gpu_backend,
        "precision": precision,
        "coincidence": "combined",
    }
    full = search(bank=tmp_path / "bank.npy", **args)
    for name, step in (("bank.npy", 3), ("bank.hdf", 2)):
        assert_same(full, search(bank=tmp_path / name, bank_chunk_size=step, **args))


def test_cli_and_large_bank(tmp_path):
    bank, out = tmp_path / "spectra.h5", tmp_path / "out"
    with h5py.File(bank, "w") as f:
        f.create_dataset("templates", shape=(1025, BINS), dtype="c16", fillvalue=1 + 0j)
    h, l = (strain(tmp_path, s) for s in SITES[:2])
    subprocess.run(
        [
            "gw-mf-engine",
            "search",
            "--backend",
            "cpu",
            "--h1",
            h,
            "--l1",
            l,
            "--bank",
            bank,
            "--bank-chunk-size",
            "193",
            "--details",
            "--pycbc-hdf",
            "--out",
            out,
        ],
        check=True,
        cwd=tmp_path,
    )
    meta = json.loads((out / "summary.json").read_text())
    assert meta["bank_chunk_size"] == 193 and meta["templates"] == 1025
    for info in meta["detectors"].values():
        assert info["normalized_tile_sha256"] == []
        assert len(info["normalized_bank_sha256"]) == 64
    peaks = {s: np.load(out / f"{s}.npy") for s in SITES[:2]}
    live = np.zeros(32, bool)
    live[8:24] = True
    raw, veto = coincidences(peaks, 1025, live, live, geometry(peaks)[0])
    for label, expected in (("raw", raw), ("veto", veto)):
        np.testing.assert_array_equal(np.load(out / f"{label}.npy"), expected)
    assert veto["k"][veto["shift"] == 0].tolist() == [0]
    with h5py.File(out / "H1-triggers.hdf") as f:
        g = f["H1"]
        last = g["template_id"][g["template_id_template"][1024]]
        assert len(last) and np.all(last == 1024)
        assert g["template_boundaries"][1024] == (peaks["H1"]["k"] < 1024).sum()


@pytest.mark.parametrize("sites", [SITES[:2], SITES])
def test_global_clustering_can_restore_local_loser(sites):
    # 0 suppresses 1 locally. 1024 suppresses 0, so 1 must survive globally.
    spec = [(0, 5000, 8), (1, 5200, 6), (1024, 4800, 10)]
    hits = np.array([(k, t, r, 1, r) for k, t, r in spec], HIT)
    peaks = dict.fromkeys(sites, hits)
    live = np.ones(16, bool)
    args = (peaks, 1025, live, live, geometry(sites)[0])
    for actual, expected in zip(streamed_coincidences(*args), coincidences(*args), strict=True):
        np.testing.assert_array_equal(actual, expected)
        assert actual["k"].tolist() == [1024, 1]


def test_compact_duplicate_reference_ticks(tmp_path):
    rng = np.random.default_rng(17)
    records = np.zeros(70000, dtype=pair_dtype(3))
    records["k"] = np.arange(len(records))
    records["ticks"] = rng.integers(0, 10000, size=(len(records), 3))
    records["rank"] = rng.integers(1, 10, size=len(records))
    path = tmp_path / "shift"
    records.tofile(path)
    np.testing.assert_array_equal(
        _one_slide(path, records.dtype), _cluster(records, records["rank"])
    )


@pytest.mark.parametrize("size", [0, -2, 1025, True, 1.5])
def test_bad_chunk(size):
    with pytest.raises(ValueError, match="bank_chunk_size"):
        search(bank_chunk_size=size, backend="cpu")
