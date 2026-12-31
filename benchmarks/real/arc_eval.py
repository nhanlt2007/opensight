"""Replay disjoint Carmel controls and separate cutoff events in fresh sessions."""

import argparse
import csv
from pathlib import Path

import cv2
from opensight.bev_3d import MetricDepth
from opensight.realtime import WorldDetector

from .anticipation_eval import windows
from .pair_report import rows

ROOT = Path(__file__).parent / "v21"


def evaluate(args):
    cv2.setNumThreads(1)
    det = WorldDetector(threads=2)
    depth = MetricDepth()
    files = rows(ROOT / "carmel.csv") + rows(ROOT / "events.csv")
    with args.output.open("w") as f:
        writer = csv.DictWriter(
            f, fieldnames=["name", "frames", "last_ms", "verified", "alerts"], lineterminator="\n"
        )
        writer.writeheader()
        for r in files[args.index :: args.count]:
            policy = (
                {"converge": True}
                if args.policy == "v20"
                else {"arc": True, "verified_only": args.policy == "verified"}
            )
            result = windows(args.folder, r, det, depth, policy)
            writer.writerow(result)
            f.flush()
            print(r["name"], result["frames"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--policy", choices=["v20", "v21", "verified"], required=True)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--count", type=int, default=1)
    args = p.parse_args()
    if not 0 <= args.index < args.count:
        p.error("Invalid shard")
    evaluate(args)
