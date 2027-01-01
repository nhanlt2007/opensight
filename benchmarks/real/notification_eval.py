"""Replay Continuity candidates and screened notifications on identical measurements."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from opensight.alerts import COLLISION
from opensight.bev_3d import MetricDepth
from opensight.metric import MetricSession
from opensight.realtime import WorldDetector

from .pair_report import rows
from .path_eval import collect
from .road_eval import frames
from .screen_report import PLANS, ROOT


def street(folder, r):
    digest = hashlib.sha256()
    for k in range(int(r["frames"])):
        raw = (folder / r["name"] / f"{int(r['first']) + k:05d}.jpg").read_bytes()
        digest.update(raw)
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (720, 1280):
            raise ValueError(r["name"])
        yield k, k / 15, 15, image
    if digest.hexdigest() != r["sha256"]:
        raise ValueError(r["name"])


def evaluate(folder, group, item, det, depth):
    mode = "carmel" if "shard" in item else group
    stream = street(folder, item) if mode == "street" else frames(folder, item, mode)
    points = [[], []]
    session = None
    review, alerts, reasons = [], [], []
    try:
        for count, (_, t, fps, im) in enumerate(stream, 1):
            if session is None:
                session = MetricSession(fps, det, depth, screen=True)
            h, w = im.shape[:2]
            if w > 1280:
                im = cv2.resize(im, (1280, round(h * 1280 / w)))
            report = session.step(im, t)[0]
            if group == "cold":
                for dst, source in zip(points, (report["review_pairs"], report["alerts"])):
                    dst.extend(a["point"] for a in source if a["kind"] == COLLISION)
            collect(review, report["review_pairs"], t)
            collect(alerts, report["alerts"], t)
            reasons.extend(a["screen_basis"] for a in report["alerts"] if a["kind"] == COLLISION)
        if not session:
            raise ValueError(item["name"])
        row = [item["name"], count, json.dumps(review), json.dumps(alerts), json.dumps(reasons)]
        if group == "cold":
            row.append(json.dumps(points))
        return row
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
            ["name", "frames", "before", "after", "reasons"]
            + (["points"] if a.group == "cold" else [])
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
