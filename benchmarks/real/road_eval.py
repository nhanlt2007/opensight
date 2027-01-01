"""Replay raw and road-confirmed reports together without feeding back decisions."""

import argparse
import configparser
import csv
import hashlib
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
from opensight.alerts import COLLISION
from opensight.bev_3d import MetricDepth
from opensight.metric import MetricSession
from opensight.realtime import WorldDetector
from opensight.road_confirmation import RoadConfirmation

from .pair_report import rows
from .selective_eval import carmel
from .temporal_eval import jobs

ROOT = Path(__file__).parent


def sequence(z, name):
    base = "data/" + name + "/"
    header = configparser.ConfigParser()
    header.read_string(z.read(base + "seqinfo.ini").decode())
    s = header["Sequence"]
    fps = s.getfloat("framerate")
    for k in range(1, s.getint("seqlength") + 1):
        raw = z.read(base + f"img/{k:04d}.jpg")
        im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        yield k, (k - 1) / fps, fps, im


def frames(source, item, group):
    path = source / item["name"]
    if group == "carmel":
        for ms, im in carmel(path, item):
            yield ms, ms / 1000, 10, im
        return
    if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError(path)
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(5)
        n = 0
        while True:
            ok, im = cap.read()
            if not ok:
                break
            t = cap.get(0) / 1000
            if (
                group == "holdout"
                and t > float(item["end"]) + 0.5
                or group == "openings"
                and t >= 3
            ):
                break
            yield n if group == "tad" else t, t, fps, im
            n += 1
    finally:
        cap.release()


def evaluate(stream, group, name, det, depth):
    session = None
    gate = RoadConfirmation()
    before = []
    after = []
    try:
        for n, (k, t, fps, im) in enumerate(stream, 1):
            if session is None:
                session = MetricSession(
                    fps, det, depth, foresight=True, parallel_depth=group == "tad"
                )
            if group in ("holdout", "tad", "svmot") and im.shape[1] > 1280:
                im = cv2.resize(im, (1280, round(im.shape[0] * 1280 / im.shape[1])))
            report = session.step(im, t)[0]
            if any(a["kind"] == COLLISION for a in report["alerts"]):
                before.append(k)
            gate.apply(report)
            if any(a["kind"] == COLLISION for a in report["alerts"]):
                after.append(k)
        if not session:
            raise ValueError(name)
        return [name, n, json.dumps(before), json.dumps(after)]
    finally:
        if session:
            session.close()


def run(group, source, output, index, count):
    cv2.setNumThreads(1)
    det = WorldDetector(threads=2)
    depth = MetricDepth()
    with output.open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["name", "frames", "raw", "alerts"])
        if group == "svmot":
            with zipfile.ZipFile(source) as z:
                names = sorted(
                    p.split("/")[1]
                    for p in z.namelist()
                    if p.startswith("data/seq_") and p.endswith("/seqinfo.ini")
                )
                for name in names[index::count]:
                    w.writerow(evaluate(sequence(z, name), group, name, det, depth))
                    f.flush()
            return
        if group == "tad":
            plan = rows(ROOT / "v25/additional.csv")
        elif group == "carmel":
            plan = rows(ROOT / "v24/carmel.csv")
        else:
            plan = jobs(group, source)
        for item in plan[index::count]:
            w.writerow(evaluate(frames(source, item, group), group, item["name"], det, depth))
            f.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=["holdout", "normal", "openings", "tad", "carmel", "svmot"])
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--count", type=int, default=1)
    a = p.parse_args()
    if not 0 <= a.index < a.count:
        p.error("Invalid shard")
    run(a.group, a.source, a.output, a.index, a.count)
