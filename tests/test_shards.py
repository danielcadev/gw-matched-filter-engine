"""The unit of ranking is the full bank, even when individual ranks see ties."""

import json
import os
import subprocess
import sys

import h5py
import numpy as np
import pytest

from gw_mf_engine import load_bank, merge_shards, search
from gw_mf_engine.bank import BINS, HI, LO, RATE
from gw_mf_engine.cli import _device_mask, _shard, main
from gw_mf_engine.shards import shard_range

from .test_search import GPS, strain


def _injection(tmp_path, fmt):
    # Two frames, a nonzero slide and tied best templates on different ranks.
    bank = tmp_path / f"bank.{fmt}"
    if fmt == "hdf":
        pytest.importorskip("lalsimulation")
        with h5py.File(bank, "w") as f:
            f["mass1"] = np.r_[np.linspace(28, 43, 16), 31]
            f["mass2"] = np.full(17, 22.0)
            f["spin1z"] = np.r_[np.linspace(-0.3, 0.45, 16), -0.15]
            f["spin1z"][16] = f["spin1z"][3]
            f["spin2z"] = np.full(17, 0.2)
        rows = load_bank(bank)
    else:
        rng = np.random.default_rng(73)
        rows = np.exp(1j * rng.uniform(0, 2 * np.pi, (17, BINS)))
        rows[3] = rows[16] = 1
        np.save(bank, rows)
    spec = np.zeros(32 * 4096 // 2 + 1, complex)
    spec[LO:HI] = rows[3]
    wave = np.fft.fftshift(np.fft.irfft(spec))
    signal = np.zeros(48 * 4096)
    signal[8 * 4096 : 40 * 4096] = wave * (22e-21 / np.linalg.norm(wave))
    signal += np.roll(signal, 16 * 4096)
    h, l = (strain(tmp_path, site, seconds=48, wave=signal) for site in ("H1", "L1"))
    return h, l, bank


def _cli(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["gw-mf-engine", *map(str, args)])
    main()


@pytest.mark.parametrize("fmt", ["npy", "hdf"])
@pytest.mark.parametrize("count", [1, 2, 4, 8])
def test_sharded_cli_exact(tmp_path, monkeypatch, fmt, count):
    h, l, bank = _injection(tmp_path, fmt)
    full = search(h, l, bank, backend="cpu")
    assert full.candidates and full.candidates[0]["template"] == 3
    assert np.any(full.pairs["veto"]["shift"] != 0)
    assert all((p["t"] > 24 * RATE).any() for p in full.peaks.values())
    ref, merged = tmp_path / "full", tmp_path / "merged"
    full.write(ref, details=True)
    ranks = []
    for k in range(count):
        out = tmp_path / f"rank-{k}"
        ranks.append(out)
        _cli(
            monkeypatch,
            "search",
            "--h1",
            h,
            "--l1",
            l,
            "--bank",
            bank,
            "--backend",
            "cpu",
            "--bank-chunk-size",
            2,
            "--shard",
            f"{k}/{count}",
            "--out",
            out,
        )
        assert not (out / "candidates.csv").exists()
        a, b = shard_range(17, k, count)
        for site, hits in full.peaks.items():
            mask = (a <= hits["k"]) & (hits["k"] < b)
            np.testing.assert_array_equal(np.load(out / f"{site}.npy"), hits[mask])
    _cli(monkeypatch, "merge-shards", *reversed(ranks), "--out", merged, "--details")
    for path in ref.iterdir():
        if path.suffix in (".npy", ".csv"):
            assert (merged / path.name).read_bytes() == path.read_bytes(), path.name
    meta = json.loads((merged / "summary.json").read_text())
    assert meta["shard_count"] == count
    assert meta["slide_seconds"] == full.metadata["slide_seconds"]
    assert meta["live_gps"] == full.metadata["live_gps"]


def test_slurm_combined_and_empty_rank(tmp_path):
    bank, root = tmp_path / "bank.npy", tmp_path / "parts"
    np.save(bank, np.ones((1, BINS), complex))
    files = [strain(tmp_path, s, seconds=48) for s in ("H1", "L1", "V1")]
    full = search(
        *files[:2],
        bank,
        v1=files[2],
        backend="cpu",
        precision="hybrid",
        coincidence="combined",
        exclude_background=[(GPS + 24, GPS + 40)],
    )
    assert full.candidates
    for rank in range(2):
        env = dict(os.environ, SLURM_NTASKS="2", SLURM_PROCID=str(rank))
        subprocess.run(
            [
                "gw-mf-engine",
                "search",
                "--h1",
                files[0],
                "--l1",
                files[1],
                "--v1",
                files[2],
                "--bank",
                bank,
                "--backend",
                "cpu",
                "--coincidence",
                "combined",
                "--precision",
                "hybrid",
                "--exclude-background",
                str(GPS + 24),
                str(GPS + 40),
                "--out",
                root,
            ],
            check=True,
            env=env,
            cwd=tmp_path,
        )
    merged = merge_shards([root / "shard-1", root / "shard-0"])
    assert merged.candidates == full.candidates
    assert merged.raw == full.raw
    assert merged.slides == full.slides
    for name, expected in full.pairs.items():
        np.testing.assert_array_equal(merged.pairs[name], expected)
    merged.write(tmp_path / "final", pycbc_hdf=True)
    with h5py.File(tmp_path / "final/coincidences.hdf") as f:
        np.testing.assert_array_equal(
            f["foreground/far_per_day"], [r["far_per_day"] for r in full.candidates]
        )


def test_bad_shards(tmp_path):
    bank = tmp_path / "bank.npy"
    np.save(bank, np.ones((3, BINS), complex))
    h, l = (strain(tmp_path, s) for s in ("H1", "L1"))
    a, b = tmp_path / "a", tmp_path / "b"
    for k, path in enumerate((a, b)):
        search(h, l, bank, backend="cpu", shard=(k, 2)).write(path)
    for dirs in ([a], [b, b], [a, a, b]):
        with pytest.raises(ValueError, match="Missing or duplicate"):
            merge_shards(dirs)
    manifest = b / "shard.json"
    original = manifest.read_text()
    for key, mismatch in [("precision", "hybrid"), ("bank", {}), ("live_gps", [])]:
        manifest.write_text(json.dumps({**json.loads(original), key: mismatch}))
        with pytest.raises(ValueError, match="Incompatible"):
            merge_shards([a, b])
    manifest.write_text(original)
    data = np.load(b / "H1.npy")
    data["snr"][0] += 1
    np.save(b / "H1.npy", data)
    with pytest.raises(ValueError, match="checksum"):
        merge_shards([a, b])


def test_rank_and_device_selection():
    env = {"SLURM_PROCID": "3", "SLURM_NTASKS": "8"}
    assert _shard(None, env) == (3, 8)
    assert _shard("1/4", env) == (1, 4)
    assert _shard(None, {"SLURM_PROCID": "0", "SLURM_NTASKS": "1"}) is None
    assert _shard(None, {"SLURM_NTASKS": "8"}) is None
    for value in ("-1/4", "0/0", "4/4", "one", "2/3/4"):
        with pytest.raises(ValueError, match="shard"):
            _shard(value, {})
    assert _device_mask("hip", 2, {}) == {"HIP_VISIBLE_DEVICES": "2"}
    env = {"HIP_VISIBLE_DEVICES": "6,3", "CUDA_VISIBLE_DEVICES": "GPU-b,GPU-a"}
    assert _device_mask("hip", 1, env) == {"HIP_VISIBLE_DEVICES": "3"}
    assert _device_mask("cuda", 0, env) == {"CUDA_VISIBLE_DEVICES": "GPU-b"}
    for vendor, index in [("cpu", 0), ("hip", -1), ("cuda", 2)]:
        with pytest.raises(ValueError):
            _device_mask(vendor, index, env)
    with pytest.raises(ValueError, match="outside"):
        _device_mask("hip", 0, {"HIP_VISIBLE_DEVICES": ""})


def test_uneven_streams_cross_multiple_groups(tmp_path):
    # Use sparse deterministic peaks to exercise the on-disk merge without
    # running thousands of FFTs. Rank 1 starts in the middle of a group.
    from gw_mf_engine import ShardResult
    from gw_mf_engine.shards import HIT, _join_site
    from gw_mf_engine.streaming import GROUP

    size = 3 * GROUP + 5
    hits = np.zeros(2 * size, dtype=HIT)
    hits["k"] = np.tile(np.arange(size), 2)
    hits["t"] = np.repeat([16 * RATE, 32 * RATE], size)
    parts = []
    for k in range(2):
        first, stop = shard_range(size, k, 2)
        local = hits[(hits["k"] >= first) & (hits["k"] < stop)]
        order = np.argsort((local["k"] - first) // GROUP, kind="stable")
        mapped = np.memmap(tmp_path / "buffer", dtype=HIT, mode="w+", shape=len(local))
        mapped[:] = local[order]
        out = tmp_path / f"part-{k}"
        part = {"first": first, "stop": stop, "detectors": {"H1": {"peak_count": len(local)}}}
        ShardResult({"H1": mapped}, {"shard": part}).write(out)
        del mapped
        parts.append((out, json.loads((out / "shard.json").read_text())["shard"]))

    expected = hits[np.argsort(hits["k"] // GROUP, kind="stable")]
    np.testing.assert_array_equal(_join_site(parts, "H1", len(hits)), expected)


def test_csv_different_caps_and_custom_geometry(tmp_path):
    pytest.importorskip("lalsimulation")
    bank = tmp_path / "bank.csv"
    bank.write_text("mass1,mass2\n31,20\n32,20\n33,20\n34,20\n35,20\n")
    options = {
        "bank": bank,
        "backend": "cpu",
        "positions": {"X1": (0, 0, 0)},
        "detectors": {s: strain(tmp_path, s) for s in ("H1", "X1")},
    }
    full = search(**options)
    dirs = [tmp_path / "a", tmp_path / "b"]
    for rank, path in enumerate(dirs):
        search(**options, shard=(rank, 2), bank_chunk_size=rank + 1).write(path)
    actual = merge_shards(dirs)
    assert actual.metadata["network"] == full.metadata["network"]
    assert actual.metadata["shard_chunk_sizes"] == [1, 2]
    for site in full.peaks:
        assert len(full.peaks[site])
        np.testing.assert_array_equal(actual.peaks[site], full.peaks[site])
    assert actual.raw == full.raw and actual.candidates == full.candidates
