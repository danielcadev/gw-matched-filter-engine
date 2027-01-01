"""Offline PyCBC bank and trigger interchange on the CPU."""

import subprocess

import h5py
import numpy as np
import pytest

from gw_mf_engine import SearchResult, load_bank, search
from gw_mf_engine.bank import HI, LO
from gw_mf_engine.search import _combined

from .test_network import HIT, SITES
from .test_search import GPS, strain

HASHES = np.array([777, 121, 598], dtype=np.uint64)
PARAMS = {
    "mass1": [35.0, 28.0, 40.0],
    "mass2": [19.0, 22.0, 36.0],
    "spin1z": [0.05, -0.1, 0.7],
    "spin2z": [-0.11, 0.32, 0.0],
}


@pytest.fixture
def bank(tmp_path):
    path = tmp_path / "bank.hdf"
    with h5py.File(path, "w") as f:
        for name, values in PARAMS.items():
            f[name] = values
        f["template_hash"] = HASHES
        f["f_lower"] = [20.0, 25.0, 30.0]
        f["approximant"] = np.array([b"IMRPhenomD"] * 3)
        f.attrs["parameters"] = list(f)
        f.attrs["program"] = "offline fixture"
    return path


@pytest.fixture
def injection(tmp_path):
    pytest.importorskip("lalsimulation")
    # Build the reference through the existing CSV path, independently of HDF5.
    csv = tmp_path / "masses.csv"
    csv.write_text("mass1,mass2,spin1z,spin2z\n35,19,.05,-.11\n28,22,-.1,.32\n40,36,.7,0\n")
    reference = load_bank(csv)
    npy = tmp_path / "bank.npy"
    np.save(npy, reference)
    spec = np.zeros(32 * 4096 // 2 + 1, complex)
    spec[LO:HI] = reference[1]
    wave = np.fft.fftshift(np.fft.irfft(spec))
    wave *= 40e-21 / np.linalg.norm(wave)
    h = strain(tmp_path, "H1", wave=wave)
    l = strain(tmp_path, "L1", delay=7, wave=wave)
    return h, l, npy


def test_pycbc_bank_and_cli_match_npy(bank, injection, tmp_path):
    h, l, npy = injection
    np.testing.assert_array_equal(load_bank(bank), load_bank(npy))
    ref = search(h, l, npy, backend="cpu")
    assert ref.candidates[0]["template"] == 1
    expected, out = tmp_path / "reference", tmp_path / "run"
    ref.write(expected)
    assert not list(expected.glob("*.hdf"))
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
            "--out",
            out,
            "--details",
            "--pycbc-hdf",
        ],
        check=True,
        cwd=tmp_path,
    )
    for name in ("candidates.csv", "raw.csv", "slides.csv"):
        assert (out / name).read_bytes() == (expected / name).read_bytes()
    for key, data in {**ref.peaks, **ref.pairs}.items():
        np.testing.assert_array_equal(np.load(out / f"{key}.npy"), data)

    with h5py.File(out / "coincidences.hdf") as f:
        assert f.attrs["ifos"] == "H1 L1" and f.attrs["foreground_time"] == 16
        fg = f["foreground"]
        for field, key in (
            ("template_id", "template"),
            ("stat", "rank"),
            ("network_snr", "network_snr"),
            ("far_per_day", "far_per_day"),
        ):
            np.testing.assert_array_equal(fg[field][:], [r[key] for r in ref.candidates])
        np.testing.assert_array_equal(fg["ifar"][:], 1 / (365.25 * fg["far_per_day"][:]))
        for site, peaks in ref.peaks.items():
            hits = np.sort(peaks, order=["k", "t"])
            with h5py.File(out / f"{site}-triggers.hdf") as singles:
                g = singles[site]
                np.testing.assert_array_equal(g["template_id"][:], hits["k"])
                np.testing.assert_array_equal(g["end_time"][:], GPS + hits["t"] / 1024)
                np.testing.assert_array_equal(g["snr"][:], hits["snr"])
                np.testing.assert_array_equal(g["chisq"][:], hits["chi"] * 14)
                np.testing.assert_array_equal(g["chisq_dof"][:], 8)
                assert g["search/start_time"][0] == GPS + 8
                assert g["search/end_time"][0] == GPS + 24
                ids = fg[f"{site}/trigger_id"][:]
                np.testing.assert_array_equal(g["template_id"][:][ids], fg["template_id"][:])
                np.testing.assert_array_equal(g["end_time"][:][ids], fg[f"{site}/time"][:])


@pytest.mark.parametrize(
    "field,values,error",
    [
        ("mass2", [1], "equal lengths"),
        ("template_hash", [0, 1], "one template_hash"),
        ("mass1", [[30]], "one-dimensional"),
        ("spin2z", [0, 2, 0], "Unphysical"),
        ("spin1x", [0.1, 0, 0], "unsupported"),
    ],
)
def test_bad_bank(bank, field, values, error):
    if error == "Unphysical":
        pytest.importorskip("lalsimulation")
    with h5py.File(bank, "r+") as f:
        if field in f:
            del f[field]
        f[field] = values
    with pytest.raises(ValueError, match=error):
        load_bank(bank)


@pytest.mark.parametrize(
    "field,value,warning", [("approximant", b"TaylorF2", "IMRPhenomD"), ("f_lower", 40, "30 Hz")]
)
def test_bank_model_warning(bank, field, value, warning):
    pytest.importorskip("lalsimulation")
    with h5py.File(bank, "r+") as f:
        f[field][1] = value
    with pytest.warns(UserWarning, match=warning):
        load_bank(bank)


@pytest.mark.parametrize("empty_sites", [(), ("V1",), SITES])
def test_combined_links_and_empty_tables(tmp_path, empty_sites):
    peaks = {}
    for site, dt in zip(SITES, (0, 7, 23), strict=True):
        # Template 1 arrives first, template 0 is a double, template 2 is empty.
        hits = [(1, 2048 + dt, 8, 1, 8)]
        if site != "V1":
            hits.append((0, 4096 + dt, 6, 1, 6))
        peaks[site] = np.array([] if site in empty_sites else hits, HIT)
    live = np.ones(16, bool)
    pairs, slides, _, raw, veto = _combined(peaks, 3, GPS, live, live)
    meta = {
        "coincidence": "combined",
        "templates": 3,
        "tick_rate_hz": 1024,
        "tick_epoch_gps": GPS,
        "live_gps": [[GPS, GPS + 16]],
        "live_seconds": 16,
    }
    out = tmp_path / "combined"
    SearchResult(veto, raw, slides, peaks, pairs, meta).write(out, pycbc_hdf=True)
    with h5py.File(out / "coincidences.hdf") as f, h5py.File(out / "V1-triggers.hdf") as v:
        fg = f["foreground"]
        assert fg["ifar"].shape == (len(veto),)
        assert fg["template_id"].dtype.kind == "i"
        assert v["V1/snr"][v["V1/snr_template"][2]].size == 0
        if empty_sites == ("V1",):
            assert f.attrs["ifos"] == "H1 L1"
            assert fg["V1/trigger_id"][:].tolist() == [-1, -1]
        if not empty_sites:
            assert fg["subnetwork"][:].tolist() == [b"HLV", b"HL"]
            assert fg["H1/trigger_id"][:].tolist() == [1, 0]
            assert fg["V1/trigger_id"][:].tolist() == [0, -1]
            assert fg["V1/time"][1] == -1
            assert fg["ifar"][0] == 1 / (365.25 * veto[0]["far_per_day"])


def test_native_pycbc_roundtrip(bank, injection, tmp_path):
    pytest.importorskip("pycbc")
    from pycbc.io.hdf import ForegroundTriggers, ReadByTemplate, SingleDetTriggers
    from pycbc.waveform.bank import TemplateBank

    h, l, npy = injection
    native = tmp_path / "pycbc.h5"
    templates = TemplateBank(str(bank))
    templates.write_to_hdf(str(native)).close()
    templates.file.close()
    np.testing.assert_array_equal(load_bank(native), load_bank(npy))
    result = search(h, l, native, backend="cpu")
    out = tmp_path / "native"
    result.write(out, pycbc_hdf=True)
    paths = [out / f"{s}-triggers.hdf" for s in result.peaks]
    single = SingleDetTriggers(paths[0], "H1", bank_file=native)
    reader = ReadByTemplate(paths[0], bank=native, gating_veto_windows={})
    fg = ForegroundTriggers(out / "coincidences.hdf", native, sngl_files=paths)
    try:
        hits = np.sort(result.peaks["H1"], order=["k", "t"])
        np.testing.assert_allclose(single.rchisq, hits["chi"], rtol=1e-15)
        np.testing.assert_array_equal(single.spin2z, np.array(PARAMS["spin2z"])[hits["k"]])
        for k in range(3):
            ids = reader.set_template(k)
            np.testing.assert_array_equal(ids, np.flatnonzero(hits["k"] == k))
            np.testing.assert_array_equal(reader["snr"], hits["snr"][ids])
        rows = [result.candidates[i] for i in fg.sort_arr]
        np.testing.assert_array_equal(
            fg.get_bankfile_array("template_hash"), HASHES[[r["template"] for r in rows]]
        )
        np.testing.assert_array_equal(
            fg.get_coincfile_array("ifar"), [1 / (365.25 * r["far_per_day"]) for r in rows]
        )
        for site, (values, valid) in fg.get_snglfile_array_dict("snr").items():
            assert valid.all()
            np.testing.assert_array_equal(values, [r[f"{site.lower()}_snr"] for r in rows])
    finally:
        single.trigs_f.close()
        single.bank.close()
        reader.file.close()
        reader.bank.close()
        fg.coinc_file.close()
        fg.bank_file.close()
        for file in fg.sngl_files.values():
            file.close()
