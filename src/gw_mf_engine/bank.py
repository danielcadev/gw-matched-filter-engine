"""Positive-frequency templates on the v2 grid. Row order defines template IDs."""

import csv
import hashlib
from pathlib import Path

import h5py
import numpy as np

RATE = 1024
N = 32 * RATE
DF = 1 / 32
LO, HI = 30 * 32, 450 * 32 + 1
BINS = HI - LO
STRIDE = (BINS + 7) // 8 * 8
SCALE = 1e22
ROOTS = np.exp(2j * np.pi * np.arange(N) / N)


def _synthesize(rows):
    try:
        import lal
        import lalsimulation as sim
    except ImportError as exc:
        raise ImportError("Mass banks require the 'waveforms' extra (lalsuite)") from exc

    bank = np.empty((len(rows), BINS), dtype=np.complex128)
    for i, row in enumerate(rows):
        try:
            m1 = float(row.get("m1", row.get("mass1")))
            m2 = float(row.get("m2", row.get("mass2")))
            s1 = float(row.get("spin1z", row.get("spin", 0)))
            s2 = float(row.get("spin2z", row.get("spin", 0)))
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid masses or spins at bank row {i}") from exc
        if not (
            np.isfinite([m1, m2, s1, s2]).all()
            and m1 > 0
            and m2 > 0
            and abs(s1) <= 1
            and abs(s2) <= 1
        ):
            raise ValueError(f"Unphysical parameters at bank row {i}")
        hp, _ = sim.SimInspiralChooseFDWaveform(
            m1 * lal.MSUN_SI,
            m2 * lal.MSUN_SI,
            0,
            0,
            s1,
            0,
            0,
            s2,
            100e6 * lal.PC_SI,
            0,
            0,
            0,
            0,
            0,
            DF,
            30,
            512,
            30,
            None,
            sim.IMRPhenomD,
        )
        bank[i] = hp.data.data[LO:HI]
        if row.get("sha256_c128") and hashlib.sha256(bank[i]).hexdigest() != row["sha256_c128"]:
            raise ValueError(f"Template checksum mismatch at row {i}. Check LALSuite version.")
    return bank


def load_bank(bank):
    """Load a matrix, an NPY file or a mass table. Return in-band complex rows.

    Supply one template per row, either 30 through 450 Hz inclusive or a
    one-sided spectrum starting at DC and covering 450 Hz, in 1/32 Hz bins.
    HDF5 banks accept a 'templates' matrix or aligned-spin mass columns.
    """
    if isinstance(bank, (str, Path)):
        path = Path(bank)
        if path.suffix.lower() == ".csv":
            with path.open(encoding="utf-8", newline="") as f:
                bank = _synthesize(list(csv.DictReader(f)))
        elif path.suffix.lower() in (".h5", ".hdf5"):
            with h5py.File(path, "r") as f:
                if "templates" in f:
                    dataset = f["templates"]
                    if dataset.attrs.get("delta_f", DF) != DF:
                        raise ValueError("Expected a bank frequency spacing of 1/32 Hz")
                    bank = dataset[:]
                else:
                    names = ("mass1", "mass2", "m1", "m2", "spin1z", "spin2z", "spin")
                    fields = {name: f[name][:] for name in names if name in f}
                    if not ({"mass1", "mass2"} <= fields.keys() or {"m1", "m2"} <= fields.keys()):
                        raise ValueError("Supply templates or mass1 and mass2 in the HDF5 bank")
                    bank = _synthesize(
                        [dict(zip(fields, r)) for r in zip(*fields.values(), strict=True)]
                    )
        elif path.suffix.lower() == ".npy":
            bank = np.load(path, mmap_mode="r", allow_pickle=False)
        else:
            raise ValueError("Expected a .npy, .csv, .h5 or .hdf5 bank")

    h = np.asarray(bank)
    if h.ndim != 2 or not len(h) or not np.iscomplexobj(h):
        raise ValueError("Expected a non-empty 2D complex template matrix")
    if h.shape[1] >= HI:
        h = h[:, LO:HI]
    if h.shape[1] != BINS:
        raise ValueError(f"Expected {BINS} in-band samples or at least {HI} samples from DC")
    return h


def normalize(bank, psd):
    """Compute per-site matched-filter weights and eight equal-power bands."""
    h = np.zeros((len(bank), STRIDE), dtype=np.complex128)
    cuts = np.empty((len(h), 8), np.int32)
    weights = np.empty((len(h), 8), np.float64)
    fractions = np.arange(1, 8) / 8
    for i, row in enumerate(bank):
        row = np.asarray(row, dtype=np.complex128)
        power = 4 * DF * abs(row) ** 2 / psd
        norm2 = power.sum()
        if not np.isfinite(norm2) or norm2 <= 0:
            raise ValueError(f"Nonfinite or zero template power at row {i}")
        cuts[i, 0] = 0
        cuts[i, 1:] = 1 + np.searchsorted(np.cumsum(power) / norm2, fractions)
        if cuts[i, -1] >= BINS or (np.diff(cuts[i]) <= 0).any():
            raise ValueError(f"Cannot form eight nonempty chi-square bands at row {i}")
        weights[i] = np.add.reduceat(power, cuts[i]) / norm2
        if not (weights[i] > 0).all():
            raise ValueError(f"Zero chi-square band weight at row {i}")
        h[i, :BINS] = row * ((4 * DF * SCALE) / np.sqrt(norm2))
    return h, cuts, weights
