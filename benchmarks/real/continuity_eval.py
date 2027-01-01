"""Pair v0.25.1 path checks with v0.26 continuity on identical upstream measurements."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
from opensight.bev_3d import MetricDepth
from opensight.foresight import Foresight
from opensight.metric import MetricSession
from opensight.realtime import WorldDetector

from .pair_report import rows
from .path_eval import PLANS, ROOT, Compare, collect
from .road_eval import frames
from .temporal_eval import jobs


def windows(folder, item):
    path = folder / item["name"]
    with path.open("rb") as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
        if digest.hexdigest() != item["sha256"]:
            raise ValueError(path)
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(5)
        n = int(cap.get(7))
        size = round(10 * fps)
        if fps != float(item["fps"]) or n != int(item["frames"]) or size * 10 > n:
            raise ValueError(path)

        def read(first):
            if not cap.set(1, first) or round(cap.get(1)) != first:
                raise ValueError(first)
            for i in range(size):
                ok, im = cap.read()
                if not ok:
                    raise EOFError(path)
                yield i, i / fps, fps, im

        for j in range(10):
            start = round((n - size) * j / 9)
            yield start, read(start)
    finally:
        cap.release()


def compare(stream, detector, depth):
    session = None
    before, after = [], []
    try:
        for i, (_, t, fps, image) in enumerate(stream, 1):
            if session is None:
                session = MetricSession(fps, detector, depth, continuity=True)
                pair = Compare(session.recovery)
                pair.original = Foresight(check_paths=True)
                session.recovery = pair
            if image.shape[1] > 1280:
                image = cv2.resize(image, (1280, round(image.shape[0] * 1280 / image.shape[1])))
            pair.raw = []
            report = session.step(image, t)[0]
            collect(before, pair.raw, t)
            collect(after, report["alerts"], t)
        if not session:
            raise ValueError("empty input")
        return i, json.dumps(before), json.dumps(after)
    finally:
        if session:
            session.close()


def run(a):
    cv2.setNumThreads(1)
    det = WorldDetector(threads=2)
    depth = MetricDepth()
    plan = (
        jobs(a.group, a.folder)
        if a.group == "holdout"
        else rows(
            ROOT
            / (f"v26/{a.group}.csv" if a.group in ("tad", "normal", "traffic") else PLANS[a.group])
        )
    )
    with a.output.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["name", "start_frame", "frames", "before", "after"])
        for item in plan[a.index :: a.count]:
            mode = "carmel" if "shard" in item else a.group
            streams = (
                windows(a.folder, item) if mode == "normal" else [(0, frames(a.folder, item, mode))]
            )
            for start, stream in streams:
                writer.writerow([item["name"], start, *compare(stream, det, depth)])
                f.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "group", choices=("holdout", "carmel", "controls", "normal", "traffic", "tad")
    )
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--count", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.index < args.count:
        parser.error("Invalid shard")
    run(args)
