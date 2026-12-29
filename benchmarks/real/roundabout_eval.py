"""Full-duration regression on the 66 labeled normal Roundabout-TAU clips."""

import argparse
import csv
import hashlib
from pathlib import Path

import cv2
from opensight.bev_3d import MetricDepth
from opensight.realtime import WorldDetector

from .normal import normals
from .pair_eval import replay


def run(root, output, parts, index):
    cv2.setNumThreads(1)
    detector = WorldDetector(threads=2)
    depth = MetricDepth()
    with output.open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["name", "sha256", "frames", "duration_s", "alarms", "pair_alarms"])
        for name in normals(root)[index::parts]:
            path = root / name
            result = replay(
                path,
                detector,
                depth,
                None,
                False,
                None,
                visibility=True,
                final=True,
                protect_pairs=True,
                joint=True,
                view_aware=True,
                bridge=True,
                attribution=True,
                circulation=True,
            )
            writer.writerow(
                [
                    name,
                    hashlib.sha256(path.read_bytes()).hexdigest(),
                    result["frames"],
                    result["frames"] / result["fps"],
                    result["guarded_events"],
                    result["pair_events"],
                ]
            )
            f.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--index", type=int, default=0)
    args = p.parse_args()
    if not 0 <= args.index < args.parts:
        p.error("Invalid partition")
    run(args.root, args.output, args.parts, args.index)
