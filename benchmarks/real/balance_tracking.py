"""Measure paired overlap episodes on UA-DETRAC test image sequences."""

import argparse
import csv
import json
from pathlib import Path

import cv2
from opensight.bev_3d import MetricDepth
from opensight.realtime import WorldDetector

from .continuity_tracking import FIELDS
from .episodes_eval import Episodes
from .temporal_eval import camera


def evaluate(folder, first, output):
    cv2.setNumThreads(1)
    det, depth = WorldDetector(threads=2), MetricDepth()
    with output.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["name", "first", "policy", "sha256", *FIELDS, "episodes"])
        for path in sorted(folder.glob("detrac_*")):
            for mode in ("screen", "balance"):
                visits = Episodes()
                frames = list(camera(path, det, depth, {mode: True}, first, observe=visits))
                counts = [sum(r[k] for r in frames) for k in FIELDS]
                w.writerow(
                    [
                        path.name,
                        first,
                        mode,
                        frames[-1]["sha256"],
                        *counts,
                        json.dumps(visits.complete),
                    ]
                )
                f.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("first", type=int)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    evaluate(args.folder, args.first, args.output)
