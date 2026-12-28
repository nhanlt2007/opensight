"""Run complete negative clips, counting any alert per clip and disjoint time window."""

import argparse
import csv
from pathlib import Path

import cv2
from opensight.bev_3d import MetricDepth
from opensight.conflict import LEVELS
from opensight.realtime import WorldDetector

from .guard_eval import replay
from .normal import normals


def main(root, dest):
    cv2.setNumThreads(2)
    detector = WorldDetector()
    depth = MetricDepth()
    records = []
    for name in normals(root):
        path = root / name
        with_video = cv2.VideoCapture(str(path))
        expected = int(with_video.get(cv2.CAP_PROP_FRAME_COUNT))
        with_video.release()
        result = replay(path, detector, depth, negative=True)
        if result["frames"] != expected or not expected:
            raise ValueError((name, expected, result["frames"]))
        print(
            name,
            result["frames"],
            result["guarded_frames"],
            result["balanced_frames"],
            result["review_frames"],
            flush=True,
        )
        records.append(result)
    with dest.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    for name in LEVELS:
        print(
            name,
            "clips",
            sum(r[name + "_frames"] > 0 for r in records),
            len(records),
            "windows",
            sum(r[name + "_windows"] for r in records),
            sum(r["windows"] for r in records),
            "frames",
            sum(r[name + "_frames"] for r in records),
            sum(r["frames"] for r in records),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    main(args.root, args.dest)
