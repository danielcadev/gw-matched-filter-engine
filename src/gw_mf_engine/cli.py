"""Command-line interface to the public search API."""

import argparse
from pathlib import Path

from .search import search


def main():
    parser = argparse.ArgumentParser(
        prog="gw-mf-engine", description="Search coincident GWOSC strain"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("search", help="Run the two-detector search")
    run.add_argument("--h1", type=Path, nargs="+", required=True, help="Hanford GWOSC HDF5 files")
    run.add_argument(
        "--l1", type=Path, nargs="+", required=True, help="Livingston GWOSC HDF5 files"
    )
    run.add_argument("--bank", type=Path, required=True, help="CSV, NPY or HDF5 template bank")
    run.add_argument("--start", type=int, help="First scored GPS second")
    run.add_argument("--duration", type=int, help="Scored span in seconds (multiple of 16)")
    run.add_argument("--backend", choices=["auto", "cpu", "hip"], default="auto")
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
    run.add_argument("--details", action="store_true", help="Save peak and pair arrays as NPY")
    args = vars(parser.parse_args())
    args.pop("command")
    out, details = args.pop("out"), args.pop("details")
    if out.exists():
        parser.error("Choose a new output directory")
    try:
        result = search(**args)
        result.write(out, details=details)
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))
    print(
        f"{result.metadata['backend']} {result.metadata['precision']}, "
        f"{result.metadata['live_seconds']} live seconds, "
        f"{len(result.candidates)} candidates after veto. Results in {out}"
    )
