"""Compare independently stateful notification gates on the same video measurements."""

import argparse
import csv
import json
from pathlib import Path

import cv2
from opensight.bev_3d import MetricDepth
from opensight.confirmation import RepeatPair
from opensight.metric import MetricSession
from opensight.realtime import WorldDetector

from .balance_report import PLANS, ROOT
from .pair_report import rows
from .path_eval import collect
from .road_eval import frames


def evaluate(folder, group, item, det, depth):
    stream = frames(folder, item, "carmel" if "shard" in item else group)
    session = None
    repeat = RepeatPair()
    extra = []
    before, after, candidates = [], [], []
    try:
        for count, (_, t, fps, im) in enumerate(stream, 1):
            if session is None:
                session = MetricSession(fps, det, depth, balance=True)
            h, w = im.shape[:2]
            if w > 1280:
                im = cv2.resize(im, (1280, round(h * 1280 / w)))
            report = session.step(im, t)[0]
            collect(before, session.recovery.baseline, t)
            collect(candidates, report["approach_pairs"], t)
            collect(after, report["alerts"], t)
            if group == "repeat":
                repeat.apply(report)
                collect(extra, report["alerts"], t)
        if not session:
            raise ValueError(item["name"])
        result = [
            item["name"],
            count,
            json.dumps(before),
            json.dumps(after),
            json.dumps(candidates),
        ]
        if group == "repeat":
            result.append(json.dumps(extra))
        return result
    finally:
        if session:
            session.close()
        stream.close()


def run(a):
    cv2.setNumThreads(1)
    det, depth = WorldDetector(threads=2), MetricDepth()
    with a.output.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["name", "frames", "before", "after", "candidates"]
            + (["repeated"] if a.group == "repeat" else [])
        )
        for item in rows(ROOT / PLANS[a.group])[a.index :: a.count]:
            w.writerow(evaluate(a.folder, a.group, item, det, depth))
            f.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=PLANS)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--index", type=int, default=0)
    args = p.parse_args()
    if not 0 <= args.index < args.count:
        p.error("Invalid shard")
    run(args)
