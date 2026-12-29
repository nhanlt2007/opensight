"""Report raw and confirmed alerts on two disjoint intervals of each UA-DETRAC test scene."""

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


def run(path, start, det, depth):
    session = MetricSession(25, det, depth, temporal=True)
    digest = hashlib.sha256()
    events = []
    try:
        for k in range(125):
            p = path / f"img{start + k:05d}.jpg"
            digest.update(p.read_bytes())
            image = cv2.imread(str(p))
            if image.shape[:2] != (540, 960):
                raise ValueError(p)
            r = session.step(image, k / 25)[0]
            for a in r["alerts"]:
                if a["kind"] == COLLISION:
                    events.append(
                        [k, r["generation"], a.get("image_ids", ()), a.get("bridged_ids", ())]
                    )
    finally:
        session.close()
    return {
        "scene": path.name,
        "start": start,
        "frames": 125,
        "events": json.dumps(events),
        "digest": digest.hexdigest(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--count", type=int, default=1)
    a = p.parse_args()
    cv2.setNumThreads(1)
    det = WorldDetector(threads=2)
    depth = MetricDepth()
    with a.output.open("w") as f:
        w = csv.DictWriter(
            f, fieldnames=["scene", "start", "frames", "events", "digest"], lineterminator="\n"
        )
        w.writeheader()
        for folder in sorted((a.data / "test").glob("detrac_*"))[a.index :: a.count]:
            for sub, start in [("test", 1), ("later", 251)]:
                w.writerow(run(a.data / sub / folder.name, start, det, depth))
                f.flush()
            print(folder.name, flush=True)
