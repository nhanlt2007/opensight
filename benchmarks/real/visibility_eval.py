"""Paired raw replays. Run once per release using the same ordered files."""

import argparse
import csv
import hashlib
from pathlib import Path

import cv2
from opensight.bev_3d import MetricDepth
from opensight.realtime import WorldDetector

from .accident_data import selection
from .pair_eval import replay
from .pair_report import rows

ROOT = Path(__file__).parent / "v09"


def run(args):
    cv2.setNumThreads(1)
    selection(args.crash)
    labels = {Path(r["path"]).name: r for r in rows(args.crash / "metadata-real.csv")}
    root = (
        ROOT.parent / "v10/final"
        if args.release_test
        else ROOT.parent / "v10"
        if args.v10_test
        else ROOT / "check"
        if args.check
        else ROOT / "final"
        if args.final
        else ROOT
    )
    cohort10 = args.v10_test or args.release_test
    anchors = {a["clip"]: a for a in rows(root / "anchors.csv")}
    detector = WorldDetector(threads=2)
    depth = MetricDepth()
    args.output.mkdir(parents=True, exist_ok=True)
    for group in args.groups:
        files = [a for a in rows(root / "manifest.csv") if a["group"] == group]
        folder = args.media / ("unseen" if group == "fresh" else "highway")
        out = args.output / (group + ".csv")
        with out.with_suffix(".part").open("w") as f:
            for i, a in enumerate(files):
                path = folder / a["name"]
                if hashlib.sha256(path.read_bytes()).hexdigest() != a["sha256"]:
                    raise ValueError(path)
                anchor = anchors.get(path.stem)
                result = replay(
                    path,
                    detector,
                    depth,
                    labels[path.name] if group == "fresh" else None,
                    False,
                    anchor,
                    visibility=True,
                    legacy_pairs=args.legacy_pairs,
                    final=args.final or args.check or args.retest or cohort10,
                    bridge=args.v11_regression,
                    joint=(cohort10 and not args.v09) or (args.check and args.retest),
                    view_aware=args.release_test or args.retest and (args.v10_test or args.check),
                    protect_pairs=args.check or args.retest or cohort10,
                )
                if args.v11_regression:
                    result = {"group": group, **result}
                result = {"clip": path.stem, **result}
                if not i:
                    writer = csv.DictWriter(f, fieldnames=list(result), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(result)
                f.flush()
                print(group, i + 1, path.name, result["frames"], flush=True)
        out.with_suffix(".part").replace(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("crash", "media", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("groups", nargs="+", choices=["fresh", "street", "elevated", "lowlight"])
    p.add_argument("--legacy-pairs", action="store_true", help="Run the v0.8 decision and tracker")
    trial = p.add_mutually_exclusive_group()
    trial.add_argument(
        "--check", action="store_true", help="Run release policy on the third cohort"
    )
    trial.add_argument(
        "--final", action="store_true", help="Use second cohort and dim-scene verification"
    )
    p.add_argument(
        "--retest",
        action="store_true",
        help="Apply released settings to earlier trials. With --check replay 0.10 on 0.9 files",
    )
    trial.add_argument("--v10-test", action="store_true", help="Score the frozen 0.10 cohort")
    trial.add_argument(
        "--release-test", action="store_true", help="Evaluate the 0.10 release cohort"
    )
    p.add_argument("--v09", action="store_true", help="Score the 0.9 baseline on the 0.10 cohort")
    p.add_argument(
        "--v11-regression", action="store_true", help="Apply 0.11 to the 0.10 release sample"
    )
    args = p.parse_args()
    if args.v11_regression and (not args.release_test or args.v09):
        p.error("--v11-regression requires --release-test without --v09")
    if (args.v09 and not (args.v10_test or args.release_test)) or (
        (args.v10_test or args.release_test) and args.legacy_pairs
    ):
        p.error("Use --v10-test or --release-test alone or with --v09")
    run(args)
