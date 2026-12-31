"""Command-line interface to the public search API."""

import argparse
from pathlib import Path

from .search import BACKENDS, search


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
    run.add_argument("--bank", type=Path, required=True, help="CSV, NPY or HDF5 template bank")
    run.add_argument("--start", type=int, help="First scored GPS second")
    run.add_argument("--duration", type=int, help="Scored span in seconds (multiple of 16)")
    run.add_argument("--backend", choices=BACKENDS, default="auto")
    run.add_argument("--precision", choices=["fp64", "hybrid"], default="fp64")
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
    run.add_argument(
        "--out", type=Path, required=True, help="New directory for CSV and JSON results"
    )
    run.add_argument(
        "--details", action="store_true", help="Save peak and coincidence arrays as NPY"
    )
    args = vars(parser.parse_args())
    args.pop("command")
    out, details = args.pop("out"), args.pop("details")
    if out.exists():
        parser.error("Choose a new output directory")
    try:
        detectors, positions = {}, {}
        for site, *paths in args.pop("detector"):
            if not paths or site in detectors:
                parser.error("Use --detector IFO FILE [FILE ...] once per detector")
            detectors[site] = paths
        for site, *xyz in args.pop("position"):
            if site in positions:
                parser.error(f"Duplicate position for {site}")
            positions[site] = tuple(map(float, xyz))
        result = search(**args, detectors=detectors, positions=positions)
        result.write(out, details=details)
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))
    print(
        f"{result.metadata['backend']} {result.metadata['precision']}, "
        f"{result.metadata['live_seconds']} live seconds, "
        f"{len(result.candidates)} candidates after veto. Results in {out}"
    )
