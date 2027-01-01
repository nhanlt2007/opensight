"""Refit the arc forest with hard negatives from older fixed-camera replays."""

import argparse
import json
from pathlib import Path

import cv2
from opensight.advance import eligible
from opensight.bev_3d import MetricDepth
from opensight.foresight import Foresight
from opensight.metric import MetricSession
from opensight.realtime import WorldDetector

from benchmarks.real.selective_eval import carmel

from .train_arc import ROOT, fit, rows, sources


def inputs():
    omitted = {r["sha256"] for r in rows(ROOT / "v19/carmel.csv")}
    old = [r for r in sources() if r["sha256"] not in omitted]
    extra = [
        r
        for p in ("v24/carmel", "paths/controls", "screen/fresh")
        for r in rows(ROOT / (p + ".csv"))
    ]
    excluded = [
        r
        for p in ("v14/holdout", "v27/transfer", "v27/cuts", "v27/near", "v27/audit", "v27/repeat")
        for r in rows(ROOT / (p + ".csv"))
    ]
    hashes = {r["sha256"] for r in old + extra}
    if (
        len(old) != 346
        or len(extra) != 222
        or len(hashes) != 568
        or not hashes.isdisjoint(r["sha256"] for r in excluded)
        or any(r["label"] != "0" for r in extra)
    ):
        raise ValueError("Check training manifests")
    return old, extra


def negatives(pairs):
    return [[0, 0, *v] for p, v in pairs if eligible(v) and not p["bridged_ids"]]


class Collector(Foresight):
    def __init__(self):
        super().__init__(continuity=True)
        self.values = []

    def candidates(self, ts, d, rows, offset):
        if self.active:
            self.values.extend(negatives(rows))
        return super().candidates(ts, d, rows, offset)


def extract(folder, cache, items):
    cv2.setNumThreads(1)
    det, depth = WorldDetector(threads=2), MetricDepth()
    for r in items:
        session = MetricSession(10, det, depth, screen=True)
        collector = Collector()
        session.recovery.review = collector
        try:
            for ms, im in carmel(folder / r["name"], r):
                session.step(im, ms / 1000)
        finally:
            session.close()
        (cache / (r["sha256"] + ".json")).write_text(json.dumps(collector.values, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="Existing train_arc cache for base inputs")
    parser.add_argument("output", type=Path)
    parser.add_argument("--controls", type=Path)
    args = parser.parse_args()
    old, new = inputs()
    if args.controls:
        extract(args.controls, args.cache, new)
    fit(args.cache, args.output, items=old + new, mine=True)
