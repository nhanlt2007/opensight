"""Compare path checks on identical video-derived tracks. No labels enter either ranker."""

import argparse
import csv
import json
from pathlib import Path

import cv2
from opensight.alerts import COLLISION
from opensight.bev_3d import MetricDepth
from opensight.foresight import Foresight
from opensight.metric import MetricSession
from opensight.realtime import WorldDetector

from .pair_report import rows
from .road_eval import frames
from .temporal_eval import jobs

ROOT = Path(__file__).parent
PLANS = {
    "holdout": "v14/holdout.csv",
    "carmel": "v24/carmel.csv",
    "controls": "paths/controls.csv",
    "highway": "paths/highway.csv",
    "tad": "paths/tad.csv",
    "accident": "paths/accident.csv",
}


class Compare:
    """Share only the upstream measurements, including the reset signal."""

    def __init__(self, checked):
        self.original = Foresight()
        self.checked = checked
        self.raw = []

    def step(self, ts, d, alerts, threshold, reset=False):
        self.raw = self.original.step(ts, dict(d), list(alerts), threshold, reset)
        return self.checked.step(ts, d, alerts, threshold, reset)


def collect(target, alerts, t):
    for event in alerts:
        if event["kind"] == COLLISION:
            target.append([t, event["evidence"], event["image_ids"], event.get("bridged_ids", ())])


def evaluate(group, folder, item, detector, depth):
    mode = "carmel" if "shard" in item else group
    session = None
    before, after = [], []
    try:
        for i, (_, t, fps, image) in enumerate(frames(folder, item, mode)):
            if session is None:
                session = MetricSession(fps, detector, depth, foresight=True, check_paths=True)
                pair = Compare(session.recovery)
                session.recovery = pair
            if image.shape[1] > 1280:
                image = cv2.resize(image, (1280, round(image.shape[0] * 1280 / image.shape[1])))
            pair.raw = []
            report = session.step(image, t)[0]
            collect(before, pair.raw, t)
            collect(after, report["alerts"], t)
        if (
            not session
            or group in ("accident", "highway", "tad")
            and abs(i + 1 - int(item["frames"])) > 2
        ):
            raise ValueError(item["name"])
        return item["name"], i + 1, json.dumps(before), json.dumps(after)
    finally:
        if session:
            session.close()


def run(a):
    cv2.setNumThreads(1)
    detector = WorldDetector(threads=2)
    depth = MetricDepth()
    plan = jobs(a.group, a.folder) if a.group == "holdout" else rows(ROOT / PLANS[a.group])
    with a.output.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["name", "frames", "before", "after"])
        for item in plan[a.index :: a.count]:
            writer.writerow(evaluate(a.group, a.folder, item, detector, depth))
            f.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=PLANS)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--count", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.index < args.count:
        parser.error("Invalid shard")
    run(args)
