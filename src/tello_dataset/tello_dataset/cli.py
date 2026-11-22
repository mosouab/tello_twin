"""Command line (spec 9.1):

    python -m tello_dataset build dataset/<source>/raw/<session>/<flight_id> --out dataset/<source>/processed/v1.0
                                  [--rate 100]
    python -m tello_dataset build-all dataset/<source>/raw --out dataset/<source>/processed/v1.0 [--rate 100]
    python -m tello_dataset manifest dataset/<source>/processed/v1.0
    python -m tello_dataset split dataset/<source>/processed/v1.0 [--seed 0] [--val 0.15] [--test 0.15]
                                  [--passed-only] [--force]

Exit codes: 0 success, 1 an input could not be processed (build-all: at least one flight failed).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .bag import FlightError
from .build import BuildOptions, build_one
from .catalog import write_card, write_manifest, write_splits


def summary(q: dict) -> str:
    failed = [k for k, ok in q["checks"].items() if not ok]
    verdict = "passed" if q["passed"] else "FLAGGED (" + ", ".join(failed) + ")"
    return f"{q['flight_id']}: {q['rows']} rows, {q['duration_s']:.1f} s, {verdict}"


def flight_dirs(raw_root) -> list[Path]:
    """Every <session>/<flight_id> folder holding a flight.yaml under raw_root, sorted."""
    return sorted(p.parent for p in Path(raw_root).glob("*/*/flight.yaml"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tello_dataset", description="Tello dataset builder (spec 9).")
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="build one flight")
    b.add_argument("flight_dir")
    ba = sub.add_parser("build-all", help="build every flight under a raw folder")
    ba.add_argument("raw_root")
    for p in (b, ba):
        p.add_argument("--out", required=True, help="processed folder, e.g. dataset/fake/processed/v1.0")
        p.add_argument("--rate", type=float, default=100.0, help="output grid rate in Hz (default 100)")
    m = sub.add_parser("manifest", help="write manifest.csv and README.md of a processed folder")
    m.add_argument("processed_dir")
    s = sub.add_parser("split", help="write splits.yaml (by flight) of a processed folder")
    s.add_argument("processed_dir")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--val", type=float, default=0.15)
    s.add_argument("--test", type=float, default=0.15)
    s.add_argument("--passed-only", action="store_true", help="only flights that pass the quality checks")
    s.add_argument("--force", action="store_true", help="replace an existing splits.yaml")
    a = ap.parse_args(argv)
    try:
        if a.command == "build":
            print(summary(build_one(a.flight_dir, a.out, BuildOptions(rate=a.rate))))
        elif a.command == "build-all":
            dirs = flight_dirs(a.raw_root)
            if not dirs:
                raise FlightError(f"no flight folders (*/*/flight.yaml) under {a.raw_root}")
            failures = 0
            for d in dirs:
                try:
                    print(summary(build_one(d, a.out, BuildOptions(rate=a.rate))))
                except Exception as e:                      # noqa: BLE001 one bad flight must not stop the rest
                    failures += 1
                    print(f"{d.name}: FAILED: {e}", file=sys.stderr)
            print(f"{len(dirs) - failures} of {len(dirs)} flights built into {a.out}")
            return 1 if failures else 0
        elif a.command == "manifest":
            print(write_manifest(a.processed_dir))
            print(write_card(a.processed_dir))
        else:
            print(write_splits(a.processed_dir, a.seed, a.val, a.test, a.passed_only, a.force))
    except (FlightError, ValueError, FileExistsError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0
