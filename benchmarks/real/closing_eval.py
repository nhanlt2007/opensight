"""Score the review-only closing-pair field exactly at existing marked frames."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
from opensight.bev_3d import MetricDepth
from opensight.metric import MetricSession
from opensight.realtime import WorldDetector

from .pair_report import rows

ROOT = Path(__file__).parent / "v15"


def evaluate(folder, det, depth):
    prior = ROOT.parent / "v14"
    hashes = {a["name"]: a["sha256"] for a in rows(prior / "rear.csv") + rows(ROOT / "rear.csv")}
    marks = rows(ROOT / "rear.csv") + [
        a for a in rows(prior / "anchors.csv") if a["group"] == "rear"
    ]
    for a in marks:
        if not a["ax"]:
            continue
        p = folder / a["name"]
        if hashlib.sha256(p.read_bytes()).hexdigest() != hashes[p.name]:
            raise ValueError(p)
        cap = cv2.VideoCapture(str(p))
        session = MetricSession(cap.get(5), det, depth, temporal=True)
        try:
            for _ in range(int(a["frame"]) + 1):
                ok, image = cap.read()
                if not ok:
                    raise ValueError(p)
                report = session.step(image, cap.get(0) / 1000)[0]
            yield {
                "name": p.name,
                "frame": a["frame"],
                "boxes": json.dumps({r["id"]: r["box"] for r in report["image_tracks"]}),
                "candidate": json.dumps(report["closing_pair"]),
            }
        finally:
            cap.release()
            session.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("media", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    cv2.setNumThreads(1)
    with a.output.open("w") as f:
        w = csv.DictWriter(
            f, fieldnames=["name", "frame", "boxes", "candidate"], lineterminator="\n"
        )
        w.writeheader()
        for r in evaluate(a.media, WorldDetector(threads=2), MetricDepth()):
            w.writerow(r)
            f.flush()
            print(r["name"], flush=True)
