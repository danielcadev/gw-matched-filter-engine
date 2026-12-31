"""Public v2 fingerprints cover every peak, veto bit, pair, tail and FAR."""

import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from gw_mf_engine import search

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "measurements/phase6_v2/checks.json"
MODES = [
    ("cpu", "fp64"),
    ("cpu", "hybrid"),
    pytest.param("gpu", "fp64", marks=pytest.mark.gpu),
    pytest.param("gpu", "hybrid", marks=pytest.mark.gpu),
]


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def inputs(data, hour):
    if hour == "150914":
        return {
            "h1": data / "hour/H1.h5",
            "l1": data / "hour/L1.h5",
            "start": 1126257663,
            "exclude": [(1126259423, 1126259503)],
        }
    files = {
        site.lower(): [data / f"phase5_5/{site}-{p}.h5" for p in ("early", "late")]
        for site in ("H1", "L1")
    }
    return dict(**files, start=1239079391, exclude_background=[(1239082223, 1239082303)])


def check_records(result, hour):
    assert hashlib.sha256(REFERENCE.read_bytes()).hexdigest() == (
        "2b5c372fe098192340d6e97af35638b432e71d36c67137d5d353c354729f136b"
    )
    ref = json.loads(REFERENCE.read_text())[hour + "-1-v2"]
    # The original O1 tick epoch was the start of the 4096 s file.
    offset = 240 * 1024 if hour == "150914" else 0
    meta = result.metadata
    assert meta["frames"] == 225 and meta["templates"] == 1000
    assert meta["live_seconds"] == ref["pairs"]["live"]
    assert meta["slide_seconds"] == ref["pairs"]["exposure"] == 1342120
    for site, z in result.peaks.items():
        info = meta["detectors"][site]
        assert [
            info["psd_sha256"],
            *info["normalized_tile_sha256"],
            info["weighted_strain_sha256"],
        ] == ref[site]["inputs"]
        assert len(z) == ref[site]["peaks"]
        assert (z["chi"] > 3).sum() == ref[site]["rejected"]
        identity = np.column_stack([z["k"], z["t"] + offset, z["chi"] > 3]).astype("<i4")
        assert digest(identity) == ref[site]["identity_veto_sha256"]
    for name, fg in (("raw", result.raw), ("veto", result.candidates)):
        z = result.pairs[name]
        expected = ref["pairs"][name]
        assert len(fg) == expected["foreground"]
        assert len(z) == expected["rows"]
        signature = np.column_stack([z["shift"], z["k"], z["h"] + offset, z["l"] + offset]).astype(
            "<i4"
        )
        assert digest(signature) == expected["identity_sha256"]
        tails = np.array(
            [(r["tail"], r["far_per_day"]) for r in fg], dtype=[("tail", "<i8"), ("far", "<f8")]
        )
        assert digest(tails) == expected["tails_far_sha256"]
    if hour == "190412":
        event = result.candidates[0]
        assert event["template"] == 658
        assert round(event["network_snr"], 4) == 18.1447
        assert event["far_per_day"] == ref["event"]["veto"]["far_day"]
        for site in ("H1", "L1"):
            actual = event[site.lower() + "_gps"]
            assert (actual - meta["tick_epoch_gps"]) * 1024 == ref["event"][site]["tick"]
        np.testing.assert_allclose(
            event["network_snr"], ref["event"]["network"], rtol=2e-11, atol=2e-10
        )


def check_local_floats(result, folder):
    """Optional full pointwise checks when v2 binary outputs are available."""
    single = [
        ("trial", "<i2"),
        ("k", "<i2"),
        ("t", "<i4"),
        ("snr", "<f8"),
        ("chi", "<f8"),
        ("rw", "<f8"),
    ]
    pair = [("shift", "<i2"), ("k", "<i2"), ("h", "<i4"), ("l", "<i4"), ("rank", "<f8")]
    with (folder / "slides.csv").open() as f:
        assert [{k: int(v) for k, v in row.items()} for row in csv.DictReader(f)] == result.slides
    for site, z in result.peaks.items():
        ref = np.fromfile(folder / (site + ".bin"), dtype=single)
        for field in ("snr", "rw", "chi"):
            atol, rtol = (1e-8, 1e-9) if field == "chi" else (2e-10, 2e-11)
            np.testing.assert_allclose(z[field], ref[field], rtol=rtol, atol=atol)
    for mode, z in result.pairs.items():
        ref = np.fromfile(folder / (mode + ".bin"), dtype=pair)
        np.testing.assert_allclose(z["rank"], ref["rank"], rtol=2e-11, atol=2e-10)


@pytest.mark.regression
@pytest.mark.parametrize("hour", ["150914", "190412"])
@pytest.mark.parametrize("backend,precision", MODES)
def test_v2_hour(hour, backend, precision, request):
    if "GW_MF_DATA" not in os.environ:
        pytest.skip("Set GW_MF_DATA to the GWOSC fixture root")
    if backend == "gpu":
        backend = request.getfixturevalue("gpu_backend")
    data = Path(os.environ["GW_MF_DATA"])
    bank = data / "hour/bank.npy"
    if not bank.exists():
        bank = ROOT / "measurements/phase2/bank.csv"
    result = search(
        **inputs(data, hour), bank=bank, duration=3600, backend=backend, precision=precision
    )
    assert result.metadata["backend"] == backend and result.metadata["precision"] == precision
    check_records(result, hour)
    if "GW_MF_V2_RESULTS" in os.environ:
        check_local_floats(result, Path(os.environ["GW_MF_V2_RESULTS"]) / f"{hour}-1-v2")
