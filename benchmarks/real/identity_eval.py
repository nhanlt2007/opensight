"""Inspect identity at manually marked frames. No labels enter the online session."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
from opensight.alerts import COLLISION
from opensight.bev_3d import MetricDepth
from opensight.metric import MetricSession
from opensight.realtime import WorldDetector

from .recovery_eval import ROOT, rows


def audit(path, mark, det, depth, recovery):
    cap = cv2.VideoCapture(str(path))
    ts = float(mark["ts"])
    session = MetricSession(cap.get(5), det, depth, recovery=recovery)
    pairs = []
    boxes = None
    n = 0
    try:
        while True:
            ok, im = cap.read()
            if not ok:
                break
            t = cap.get(0) / 1000
            if t > ts + 0.35:
                break
            if mark["group"] != "rear" and im.shape[1] > 1280:
                im = cv2.resize(im, (1280, round(im.shape[0] * 1280 / im.shape[1])))
            report = session.step(im, t)[0]
            if n == int(mark["frame"]):
                assert abs(t - ts) < 0.001
                boxes = {r["id"]: r["box"] for r in report["image_tracks"]}
                bridged = [r["id"] for r in report["image_tracks"] if r.get("bridged")]
            if t >= ts - 0.75:
                for a in report["alerts"]:
                    if a["kind"] == COLLISION and a["source"] == "image_pair":
                        pairs.append([t, a["evidence"], *a["image_ids"]])
            n += 1
        if boxes is None:
            raise ValueError(path)
        return {
            "name": path.name,
            "boxes": json.dumps(boxes),
            "bridged": json.dumps(bridged),
            "pairs": json.dumps(pairs),
        }
    finally:
        session.close()
        cap.release()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("holdout", "prior", "rear", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--recovery", action="store_true")
    a = p.parse_args()
    cv2.setNumThreads(1)
    det = WorldDetector(threads=2)
    depth = MetricDepth()
    expected = {
        r["name"]: r["sha256"]
        for f in [ROOT / "holdout.csv", ROOT / "rear.csv", ROOT.parent / "v13/round_plan.csv"]
        for r in rows(f)
    }
    with a.output.open("w") as f:
        w = csv.DictWriter(f, fieldnames=["name", "boxes", "bridged", "pairs"], lineterminator="\n")
        w.writeheader()
        for mark in rows(ROOT / "anchors.csv"):
            if not mark["ax"]:
                continue
            path = getattr(a, mark["group"]) / mark["name"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected[path.name]:
                raise ValueError(path)
            w.writerow(audit(path, mark, det, depth, a.recovery))
            f.flush()
            print(path.name, flush=True)
