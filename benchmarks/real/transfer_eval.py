"""Compare notification frequency on additional accident-labelled TAD videos."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
from opensight.alerts import COLLISION
from opensight.bev_3d import MetricDepth
from opensight.metric import MetricSession
from opensight.reader import FileReader
from opensight.realtime import WorldDetector

from .pair_report import rows
from .selective_eval import ROOT, Paired


def replay(path, item, detector, depth):
    if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError(path)
    cap = cv2.VideoCapture(str(path))
    reader = FileReader(cap, width=1280, prefetch=True)
    session = MetricSession(cap.get(5), detector, depth, selective=True, parallel_depth=True)
    session.recovery = paired = Paired()
    events = {"v16": [], "v17": []}
    frames = 0
    try:
        while True:
            ts, image = reader.read()
            if image is None:
                break
            paired.before = []
            r = session.step(image, ts)[0]
            old = paired.before if r.get("selective") else r["alerts"]
            for key, alerts in [("v16", old), ("v17", r["alerts"])]:
                for a in alerts:
                    if a["kind"] == COLLISION:
                        events[key].append([frames, ts, list(a.get("image_ids", ()))])
            frames += 1
        if not frames or abs(frames - int(item["frames"])) > 2:
            raise ValueError((path, frames, item["frames"]))
    finally:
        session.close()
        reader.close()
        cap.release()
    return {
        "name": path.name,
        "frames": frames,
        **{k: json.dumps(v, separators=(",", ":")) for k, v in events.items()},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--index", type=int, default=0)
    a = p.parse_args()
    if not 0 <= a.index < a.count:
        p.error("Invalid shard")
    cv2.setNumThreads(1)
    detector = WorldDetector(threads=2)
    depth = MetricDepth()
    with a.output.open("w") as f:
        w = csv.DictWriter(f, fieldnames=["name", "frames", "v16", "v17"], lineterminator="\n")
        w.writeheader()
        for item in rows(ROOT / "extra.csv")[a.index :: a.count]:
            result = replay(a.folder / Path(item["path"]).name, item, detector, depth)
            w.writerow(result)
            f.flush()
            print(result["name"], result["frames"], flush=True)
