"""Replay the archived HWID12 regression set with the current default."""

import argparse
import csv
import hashlib
from pathlib import Path

import cv2
from opensight.bev_3d import MetricDepth
from opensight.realtime import WorldDetector

from .pair_eval import replay
from .pair_report import rows


def evaluate(root, output):
    cv2.setNumThreads(1)
    detector, depth = WorldDetector(threads=2), MetricDepth()
    files = rows(Path(__file__).parent / "v10/final/manifest.csv")
    with output.open("w") as f:
        writer = None
        for item in files:
            if item["group"] == "fresh":
                continue
            path = root / item["name"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError(path)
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
            record = {"clip": path.stem, "group": item["group"], **result}
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(record), lineterminator="\n")
                writer.writeheader()
            writer.writerow(record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    evaluate(args.root, args.output)
