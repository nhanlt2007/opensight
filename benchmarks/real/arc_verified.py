"""Independent pass through the verified-only runtime on the development events."""

import argparse
import csv
import json
from pathlib import Path

import cv2
from opensight.bev_3d import MetricDepth
from opensight.realtime import WorldDetector

from .pair_report import rows
from .temporal_eval import incident, jobs

ROOT = Path(__file__).parent / "v21"


def evaluate(folder, output):
    cv2.setNumThreads(1)
    det = WorldDetector(threads=2)
    depth = MetricDepth()
    expected = {r["name"]: r for r in rows(ROOT / "holdout_v21.csv")}
    with output.open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["name", "frames", "alarms"])
        for item in jobs("holdout", folder):
            r = incident(folder, item, det, depth, {"arc": True, "verified_only": True}, "holdout")
            prior = expected[r["name"]]
            alarms = json.loads(r["alarms"])
            if int(prior["frames"]) != r["frames"] or json.loads(prior["verified"]) != [
                a[0] for a in alarms
            ]:
                raise ValueError(r["name"])
            w.writerow([r["name"], r["frames"], r["alarms"]])
            f.flush()
            print(r["name"], r["frames"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    evaluate(args.folder, args.output)
