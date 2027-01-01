"""Command-line interface to the public search API."""

import argparse
import os
import re
from pathlib import Path

from .search import BACKENDS, COINCIDENCE_MODES, _backend, merge_shards, search
from .shards import validate_shard


def _shard(value, env):
    if value is None:
        if "SLURM_PROCID" not in env:
            return None
        if "SLURM_NTASKS" not in env:
            raise ValueError("SLURM_PROCID requires SLURM_NTASKS or an explicit --shard")
        value = f"{env['SLURM_PROCID']}/{env['SLURM_NTASKS']}"
        if value == "0/1":
            return None
    if not re.fullmatch(r"[0-9]+/[0-9]+", value):
        raise ValueError("Expected --shard k/N with zero-based k")
    return validate_shard(tuple(map(int, value.split("/"))))


def _device_mask(backend, index, env):
    """Select one visible ordinal before importing a runtime. Preserve scheduler masks."""
    if backend == "cpu" or not 0 <= index <= 2**31 - 1:
        raise ValueError("--device-id requires a GPU backend and a nonnegative device index")
    masks = {}
    for vendor in ("hip", "cuda") if backend == "auto" else (backend,):
        key = f"{vendor.upper()}_VISIBLE_DEVICES"
        # HIP also accepts CUDA_VISIBLE_DEVICES when its own mask is absent.
        current = env.get(key, env.get("CUDA_VISIBLE_DEVICES"))
        if current is None:
            masks[key] = str(index)
        else:
            visible = current.split(",")
            if any(not v.strip() or v.strip() == "-1" for v in visible[: index + 1]):
                masks[key] = ""
            else:
                masks[key] = visible[index].strip() if index < len(visible) else ""
    if not any(masks.values()):
        raise ValueError(f"Device {index} is outside the visible device list")
    return masks


def _search(args):
    detectors, positions = {}, {}
    for site, *paths in args.pop("detector"):
        if not paths or site in detectors:
            raise ValueError("Use --detector IFO FILE [FILE ...] once per detector")
        detectors[site] = paths
    for site, *xyz in args.pop("position"):
        if site in positions:
            raise ValueError(f"Duplicate position for {site}")
        positions[site] = tuple(map(float, xyz))
    device = args.pop("device_id")
    if device is not None:
        os.environ.update(_device_mask(args["backend"], device, os.environ))
        if args["backend"] == "auto" and _backend("auto")[0] == "cpu":
            raise RuntimeError("--device-id requires an accessible HIP or CUDA device")
    return search(**args, detectors=detectors, positions=positions)


def main():
    parser = argparse.ArgumentParser(
        prog="gw-mf-engine", description="Search coincident GWOSC strain"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("search", help="Search two or more detectors")
    for code, name in (("h1", "Hanford"), ("l1", "Livingston"), ("v1", "Virgo")):
        run.add_argument(f"--{code}", type=Path, nargs="+", help=f"{name} GWOSC HDF5 files")
    run.add_argument(
        "--detector",
        action="append",
        nargs="+",
        metavar=("IFO", "FILE"),
        default=[],
        help="Detector code followed by its GWOSC files, once per detector",
    )
    run.add_argument(
        "--position",
        action="append",
        nargs=4,
        metavar=("IFO", "X", "Y", "Z"),
        default=[],
        help="Earth-fixed vertex in metres for a detector without built-in coordinates",
    )
    run.add_argument(
        "--bank",
        type=Path,
        required=True,
        help="CSV, NPY or HDF5 template bank, including PyCBC .hdf and .h5",
    )
    run.add_argument(
        "--bank-chunk-size",
        type=int,
        metavar="ROWS",
        help="Stream 1 to 1024 templates per filter call (default 1024)",
    )
    run.add_argument(
        "--shard",
        metavar="k/N",
        help="Filter one zero-based bank shard (auto under multi-task srun)",
    )
    run.add_argument(
        "--device-id", type=int, help="Zero-based GPU index within the inherited visibility mask"
    )
    run.add_argument("--start", type=int, help="First scored GPS second")
    run.add_argument("--duration", type=int, help="Scored span in seconds (multiple of 16)")
    run.add_argument("--backend", choices=BACKENDS, default="auto")
    run.add_argument("--precision", choices=["fp64", "hybrid"], default="fp64")
    run.add_argument(
        "--coincidence",
        choices=COINCIDENCE_MODES,
        default="strict",
        help="Require every site (default) or combine HL doubles and HLV triples on joint live time",
    )
    for option, text in (
        ("--exclude", "Exclude centers from the entire search"),
        ("--exclude-background", "Exclude centers from PSD and time slides only"),
    ):
        run.add_argument(
            option,
            action="append",
            nargs=2,
            type=int,
            default=[],
            metavar=("FROM", "UNTIL"),
            help=text + " (GPS, repeatable)",
        )
    merge = commands.add_parser("merge-shards", help="Match a complete set of bank shards on CPU")
    merge.add_argument("directories", type=Path, nargs="+", metavar="DIR", help="Shard directories")
    for command in (run, merge):
        command.add_argument("--out", type=Path, required=True, help="New output directory")
        command.add_argument(
            "--details", action="store_true", help="Save peak and coincidence arrays as NPY"
        )
        command.add_argument(
            "--pycbc-hdf", action="store_true", help="Also write PyCBC triggers and coincidences"
        )
    args = vars(parser.parse_args())
    command = args.pop("command")
    out, details, pycbc_hdf = args.pop("out"), args.pop("details"), args.pop("pycbc_hdf")
    try:
        if command == "search":
            automatic = args["shard"] is None
            args["shard"] = _shard(args["shard"], os.environ)
            if args["shard"] is not None:
                if pycbc_hdf:
                    raise ValueError("Use --pycbc-hdf on merge-shards for the complete search")
                if automatic:
                    out /= f"shard-{args['shard'][0]}"
        if out.exists():
            parser.error("Choose a new output directory")
        if command == "merge-shards":
            result = merge_shards(args["directories"])
        else:
            result = _search(args)
            if args["shard"] is not None:
                result.write(out)
                part = result.metadata["shard"]
                print(
                    f"Shard {part['rank']}/{part['count']}, rows [{part['first']}, {part['stop']}) in {out}"
                )
                return
        result.write(out, details=details, pycbc_hdf=pycbc_hdf)
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))
    print(
        f"{result.metadata['backend']} {result.metadata['precision']}, "
        f"{result.metadata['live_seconds']} live seconds, "
        f"{len(result.candidates)} candidates after veto. Results in {out}"
    )
