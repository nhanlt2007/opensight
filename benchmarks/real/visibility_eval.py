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
    root = ROOT / "check" if args.check else ROOT / "final" if args.final else ROOT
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
                    final=args.final or args.check or args.retest,
                    protect_pairs=args.check or args.retest,
                )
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
        help="Apply release decisions to an earlier trial for regression analysis",
    )
    run(p.parse_args())
