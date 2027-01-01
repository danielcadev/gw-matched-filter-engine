"""Positive-frequency templates on the v2 grid. Row order defines template IDs."""

import csv
import hashlib
import warnings
from contextlib import contextmanager
from itertools import islice
from pathlib import Path

import h5py
import numpy as np

RATE = 1024
N = 32 * RATE
DF = 1 / 32
LO, HI = 30 * 32, 450 * 32 + 1
BINS = HI - LO
BANDS = 8
STRIDE = (BINS + 7) // 8 * 8
SCALE = 1e22
ROOTS = np.exp(2j * np.pi * np.arange(N) / N)


def _synthesize(rows, start=0):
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
            raise ValueError(f"Invalid masses or spins at bank row {start + i}") from exc
        if not (
            np.isfinite([m1, m2, s1, s2]).all()
            and m1 > 0
            and m2 > 0
            and abs(s1) <= 1
            and abs(s2) <= 1
        ):
            raise ValueError(f"Unphysical parameters at bank row {start + i}")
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
            raise ValueError(
                f"Template checksum mismatch at row {start + i}. Check LALSuite version."
            )
    return bank


def _spectra(data):
    h = np.asarray(data)
    if h.ndim != 2 or not len(h) or not np.iscomplexobj(h):
        raise ValueError("Expected a non-empty 2D complex template matrix")
    if h.shape[1] >= HI:
        h = h[:, LO:HI]
    if h.shape[1] != BINS:
        raise ValueError(f"Expected {BINS} in-band samples or at least {HI} samples from DC")
    return h


def _hdf_source(f):
    """Return a row count and a slice reader. Keep all column reads bounded."""
    data = f.get("templates")
    if isinstance(data, h5py.Dataset):
        if data.attrs.get("delta_f", DF) != DF:
            raise ValueError("Expected a bank frequency spacing of 1/32 Hz")
        if data.ndim != 2 or not len(data):
            raise ValueError("Expected a non-empty 2D complex template matrix")
        return len(data), lambda start, stop: _spectra(data[start:stop])

    masses = ("mass1", "mass2") if "mass1" in f and "mass2" in f else ("m1", "m2")
    if not all(key in f for key in masses):
        raise ValueError("Supply templates or mass1 and mass2 in the HDF5 bank")
    fields = {}
    for key in (*masses, "spin1z", "spin2z", "spin"):
        if key not in f:
            continue
        column = f[key]
        if (
            not isinstance(column, h5py.Dataset)
            or column.ndim != 1
            or column.dtype.kind not in "fiu"
        ):
            raise ValueError(f"Expected a one-dimensional numeric bank column: {key}")
        fields[key] = column
    count = len(fields[masses[0]])
    if not count or any(len(v) != count for v in fields.values()):
        raise ValueError("Bank columns must be nonempty and have equal lengths")
    if "template_hash" in f and f["template_hash"].shape != (count,):
        raise ValueError("Expected one template_hash per bank row")

    extra = ("spin1x", "spin1y", "spin2x", "spin2y", "eccentricity", "lambda1", "lambda2")
    optional = {name: f[name] for name in (*extra, "approximant", "f_lower") if name in f}
    for name, column in optional.items():
        if not isinstance(column, h5py.Dataset) or column.shape not in ((), (1,), (count,)):
            raise ValueError(f"Invalid shape for bank metadata: {name}")
    warned = set()

    def read(start, stop):
        def values(key):
            if key not in optional:
                return f.attrs.get(key)
            col = optional[key]
            return col[()] if col.size == 1 else col[start:stop]

        for key in extra:
            if key in optional and np.any(values(key) != 0):
                raise ValueError(
                    f"Nonzero {key} is unsupported by the aligned-spin IMRPhenomD bank"
                )
        model = values("approximant")
        if (
            "model" not in warned
            and model is not None
            and np.any(np.asarray(model).astype(str) != "IMRPhenomD")
        ):
            warnings.warn(
                "Using IMRPhenomD for the imported parameters despite the bank's approximant",
                UserWarning,
                stacklevel=3,
            )
            warned.add("model")
        lower = values("f_lower")
        if (
            "lower" not in warned
            and lower is not None
            and np.any(np.asarray(lower, dtype=float) > LO * DF)
        ):
            warnings.warn(
                "The engine uses 30 Hz even for templates with a higher f_lower",
                UserWarning,
                stacklevel=3,
            )
            warned.add("lower")
        columns = [column[start:stop] for column in fields.values()]
        rows = [dict(zip(fields, row, strict=True)) for row in zip(*columns, strict=True)]
        return _synthesize(rows, start)

    return count, read


@contextmanager
def bank_source(bank):
    """Open a forward-only bank reader. Read contiguous [start, stop) blocks."""
    if not isinstance(bank, (str, Path)):
        h = _spectra(bank)
        yield len(h), lambda start, stop: h[start:stop]
        return

    path = Path(bank)
    suffix = path.suffix.lower()
    if suffix == ".npy":
        # A long-lived mapping retains previously faulted pages in the process RSS.
        # Each returned slice owns its mapping until its last consumer finishes.
        def mapped():
            return _spectra(np.load(path, mmap_mode="r", allow_pickle=False))

        yield len(mapped()), lambda start, stop: mapped()[start:stop]
    elif suffix in (".hdf", ".h5", ".hdf5"):
        with h5py.File(path, "r") as f:
            yield _hdf_source(f)
    elif suffix == ".csv":
        with path.open(encoding="utf-8", newline="") as f:
            count = sum(1 for _ in csv.DictReader(f))
            if not count:
                raise ValueError("Empty mass bank")
            f.seek(0)
            rows = csv.DictReader(f)
            cursor = 0

            def read(start, stop):
                nonlocal cursor
                block = list(islice(rows, start - cursor, stop - cursor))
                cursor = stop
                return _synthesize(block, start)

            yield count, read
    else:
        raise ValueError("Expected a .npy, .csv, .hdf, .h5 or .hdf5 bank")


def load_bank(bank):
    """Return all in-band complex rows. Use search(path, ...) to stream files.

    Supply one template per row, either 30 through 450 Hz inclusive or a
    one-sided spectrum starting at DC and covering 450 Hz, in 1/32 Hz bins.
    HDF5 banks accept a 'templates' matrix or PyCBC aligned-spin mass columns.
    Mass banks always use IMRPhenomD on the engine's fixed frequency grid.
    """
    with bank_source(bank) as (count, read):
        return read(0, count)


def normalize(bank, psd):
    """Compute per-site matched-filter weights and eight equal-power bands."""
    h = np.zeros((len(bank), STRIDE), dtype=np.complex128)
    cuts = np.empty((len(h), BANDS), np.int32)
    weights = np.empty((len(h), BANDS), np.float64)
    fractions = np.arange(1, BANDS) / BANDS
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
