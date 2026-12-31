import csv
import importlib
import json
import subprocess
import sys
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from gw_mf_engine import load_bank, search
from gw_mf_engine.bank import BINS, HI, LO, N, normalize

GPS = 1234000000


def strain(tmp_path, site, *, offset=0, seconds=32, fs=4096, missing=(), invalid=()):
    """Small synthetic GWOSC file with a pulse at a known time in each detector."""
    path = tmp_path / f"{site}-{offset}.h5"
    rng = np.random.default_rng(offset + (3 if site == "H1" else 4))
    x = rng.normal(size=fs * seconds) * 1e-21
    center = (16 - offset) * fs + (0 if site == "H1" else 4 * fs // 1024)
    if 0 <= center < len(x):
        x[center] += 36e-21
    for t in missing:
        x[t * fs] = np.nan
    quality = np.full(seconds, 7, dtype=np.uint32)
    for t in invalid:
        quality[t] = 3
    with h5py.File(path, "w") as f:
        f["meta/Detector"] = site
        f["meta/GPSstart"] = GPS + offset
        f["meta/Duration"] = seconds
        f["strain/Strain"] = x
        f["strain/Strain"].attrs.update(Xstart=GPS + offset, Xspacing=1 / fs)
        f["quality/simple/DQShortnames"] = [b"DATA", b"CBC_CAT1", b"CBC_CAT2"]
        f["quality/simple/DQmask"] = quality
        f["quality/injections/InjShortnames"] = [b"NO_CBC_HW_INJ", b"NO_BURST_HW_INJ"]
        f["quality/injections/Injmask"] = np.full(seconds, 3, dtype=np.uint32)
    return path


@pytest.fixture
def pair(tmp_path):
    return strain(tmp_path, "H1"), strain(tmp_path, "L1")


def test_bank_formats_and_grid(tmp_path):
    h = np.zeros((2, N // 2 + 1), complex)
    h[:, LO:HI] = np.arange(1, BINS + 1)
    h[:, LO - 1] = h[:, HI] = 1e30
    path = tmp_path / "bank.hdf5"
    with h5py.File(path, "w") as f:
        f["templates"] = h
    np.save(tmp_path / "bank.npy", h[:, LO:HI])
    for value in (h, path, tmp_path / "bank.npy"):
        templates = load_bank(value)
        assert templates.shape == (2, 13441)
        np.testing.assert_array_equal(templates[0], np.arange(1, BINS + 1))
        _, cuts, weights = normalize(templates, np.ones(BINS))
        assert (np.diff(cuts) > 0).all()
        np.testing.assert_allclose(weights.sum(axis=1), 1)


def test_mass_bank(tmp_path):
    pytest.importorskip("lalsimulation")
    path = tmp_path / "mass.csv"
    path.write_text("m1,m2,spin\n32,19,0.2\n")
    with h5py.File(tmp_path / "mass.h5", "w") as f:
        f["mass1"], f["mass2"] = [32], [19]
        f["spin1z"], f["spin2z"] = [0.2], [0.2]
    np.testing.assert_array_equal(load_bank(path), load_bank(tmp_path / "mass.h5"))
    path.write_text("m1,m2,spin\n0,19,0.2\n")
    with pytest.raises(ValueError, match="Unphysical"):
        load_bank(path)


@pytest.mark.parametrize(
    "bank",
    [
        np.ones((2, 42), complex),
        np.zeros((0, BINS), complex),
        np.ones((2, BINS)),
        np.ones(BINS, complex),
    ],
)
def test_invalid_banks(bank):
    with pytest.raises(ValueError):
        load_bank(bank)


def test_unusable_power():
    for value in (0j, complex(np.nan, 1)):
        with pytest.raises(ValueError, match="power"):
            normalize(np.full((1, BINS), value), np.ones(BINS))
    narrow = np.zeros((1, BINS), complex)
    narrow[0, 0] = 1
    with pytest.raises(ValueError, match="nonempty"):
        normalize(narrow, np.ones(BINS))


def test_search_and_cli(pair, tmp_path):
    bank = np.ones((1, BINS), complex)
    path = tmp_path / "b.npy"
    np.save(path, bank)
    out = tmp_path / "out"
    cmd = [
        "gw-mf-engine",
        "search",
        "--h1",
        pair[0],
        "--l1",
        pair[1],
        "--bank",
        path,
        "--backend",
        "cpu",
        "--out",
        out,
        "--details",
    ]
    subprocess.run(cmd, check=True, cwd=tmp_path)
    result = search(*pair, bank, backend="cpu")
    assert result.metadata["live_gps"] == [[GPS + 8, GPS + 24]]
    assert result.metadata["slide_seconds"] == 240
    event = result.candidates[0]
    assert event["h1_gps"] == GPS + 16
    assert event["l1_gps"] == GPS + 16 + 4 / 1024
    assert event["lag_ms"] == -3.90625
    assert event["passes_veto"]
    with (out / "candidates.csv").open() as f:
        row = next(csv.DictReader(f))
    assert float(row["network_snr"]) == event["network_snr"]
    assert float(row["far_per_day"]) == event["far_per_day"]
    summary = (out / "summary.json").read_text()
    assert str(tmp_path) not in summary
    assert json.loads(summary)["backend"] == "cpu"
    np.testing.assert_array_equal(np.load(out / "veto.npy"), result.pairs["veto"])
    rerun = subprocess.run(cmd, check=False, capture_output=True, text=True, cwd=tmp_path)
    assert rerun.returncode != 0 and "new output directory" in rerun.stderr
    assert (out / "summary.json").read_text() == summary


def test_gaps_quality_and_slides(tmp_path):
    h = [strain(tmp_path, "H1", offset=64), strain(tmp_path, "H1")]
    l = strain(tmp_path, "L1", seconds=96)
    bank = np.ones((1, BINS), complex)
    result = search(h, l, bank, backend="cpu")
    m = result.metadata
    assert m["frames"] == 2
    assert m["live_gps"] == [[GPS + 8, GPS + 24], [GPS + 72, GPS + 88]]
    assert m["inputs"]["H1"]["invalid_gps"] == [[GPS + 32, GPS + 64]]
    assert m["slide_seconds"] == 32 * 31
    assert result.slides[200 + 32]["seconds"] == 0
    assert result.slides[200 - 64]["seconds"] == 16
    h = strain(tmp_path, "H1", seconds=96, missing=[2], invalid=[63])
    result = search(h, l, bank, backend="cpu", exclude_background=[(GPS + 72, GPS + 88)])
    assert result.metadata["live_gps"] == [[GPS + 24, GPS + 40], [GPS + 72, GPS + 88]]
    assert result.metadata["background_gps"] == [[GPS + 24, GPS + 40]]
    assert result.metadata["slide_seconds"] == 240


def test_mixed_native_rates_and_file_boundary(tmp_path):
    h = [strain(tmp_path, "H1", seconds=16), strain(tmp_path, "H1", offset=16, seconds=16)]
    l = strain(tmp_path, "L1", fs=16384)
    r = search(h, l, np.ones((1, BINS), complex), backend="cpu", precision="hybrid")
    assert r.metadata["frames"] == 1
    assert r.metadata["inputs"]["L1"]["fs"] == 16384
    assert r.raw[0]["lag_ms"] == -3.90625


def test_invalid_metadata_and_selection(pair):
    h, l = pair
    bank = np.ones((1, BINS), complex)
    for options in (
        {"start": GPS, "duration": 16},
        {"duration": 1},
        {"precision": "fp32"},
        {"backend": "unknown"},
        {"exclude": [(GPS + 8, GPS + 24)]},
    ):
        with pytest.raises(ValueError):
            search(h, l, bank, **options)
    with pytest.raises(ValueError, match="Expected H1"):
        search(l, h, bank, backend="cpu")
    with pytest.raises(ValueError, match="Overlapping"):
        search([h, h], l, bank, backend="cpu")
    with h5py.File(h, "r+") as f:
        f["strain/Strain"].attrs["Xstart"] = GPS + 1
    with pytest.raises(ValueError, match="metadata"):
        search(h, l, bank, backend="cpu")


def test_backend_selection(monkeypatch):
    from gw_mf_engine.search import _backend

    hip = SimpleNamespace(available=lambda: False)
    cuda = SimpleNamespace(available=lambda: True)
    monkeypatch.setitem(sys.modules, "gw_mf_engine._hip", hip)
    monkeypatch.setitem(sys.modules, "gw_mf_engine._cuda", cuda)
    assert _backend("auto") == _backend("cuda") == ("cuda", cuda)
    assert _backend("cpu")[0] == "cpu"
    with pytest.raises(RuntimeError, match="No accessible HIP"):
        _backend("hip")
    hip.available = lambda: True
    assert _backend("auto") == ("hip", hip)
    cuda.available = lambda: False
    with pytest.raises(RuntimeError, match="No accessible CUDA"):
        _backend("cuda")


def test_tile_reassembly_and_auto(pair, monkeypatch):
    module = importlib.import_module("gw_mf_engine.search")
    for name in ("hip", "cuda"):
        monkeypatch.setitem(sys.modules, f"gw_mf_engine._{name}", None)
    bank = np.exp(1j * np.arange(3)[:, None] * np.linspace(0, 4, BINS))
    full = search(*pair, bank)
    assert full.metadata["backend"] == "cpu"
    for name in ("hip", "cuda"):
        with pytest.raises(RuntimeError, match=f"{name.upper()} extension"):
            search(*pair, bank, backend=name)
    monkeypatch.setattr(module, "TILE", 2)
    tiled = search(*pair, bank, backend="cpu")
    for d in ("H1", "L1"):
        np.testing.assert_array_equal(tiled.peaks[d], full.peaks[d])
    assert tiled.candidates == full.candidates and tiled.raw == full.raw


def test_misaligned_quality_flags(pair):
    with h5py.File(pair[0], "r+") as f:
        f["quality/simple/DQmask"].attrs.update(Xspacing=1, Xstart=GPS + 1)
    with pytest.raises(ValueError, match="Misaligned"):
        search(*pair, np.ones((1, BINS), complex), backend="cpu")


def test_wrong_frequency_spacing(tmp_path):
    path = tmp_path / "freq.h5"
    with h5py.File(path, "w") as f:
        f["templates"] = np.ones((2, BINS), complex)
        f["templates"].attrs["delta_f"] = 0.25
    with pytest.raises(ValueError, match="spacing"):
        load_bank(path)
