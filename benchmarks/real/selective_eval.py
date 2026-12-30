"""Run both warning policies on identical raw detections from Seattle and Carmel."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from opensight.advance import Advance
from opensight.alerts import COLLISION
from opensight.bev_3d import MetricDepth
from opensight.metric import MetricSession
from opensight.realtime import WorldDetector
from opensight.selective import Selective

from .pair_report import rows

ROOT = Path(__file__).parent / "v17"


def seattle(path, item):
    """The first AVI frame may contain an unrelated signal."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError(path)
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps != float(item["fps"]) or not cap.grab():
            raise ValueError(path)
        # AVI duration can include empty slots. Use the dataset's frame count
        # and original presentation times instead of synthesizing dense frames.
        origin = None
        last = -1
        for i in range(1, int(item["frames"])):
            ok, im = cap.read()
            if not ok:
                raise ValueError((path, i))
            ms = round(cap.get(cv2.CAP_PROP_POS_MSEC))
            if origin is None:
                origin = ms
            if ms - origin <= last:
                raise ValueError((path, i, ms))
            last = ms - origin
            yield last, im
        if cap.grab() or last != int(item["last_ms"]):
            raise ValueError(path)
    finally:
        cap.release()


def carmel(folder, item):
    """Use actual frame timestamps and verify the exact compressed input sequence."""
    h = hashlib.sha256()
    with (folder / "times.csv").open() as f:
        indices = range(int(item["first"]), int(item["last"]) + 1)
        last = None
        for expected, (k, t) in zip(indices, csv.reader(f), strict=True):
            raw = (folder / (k + ".jpg")).read_bytes()
            h.update(t.encode())
            h.update(raw)
            ms = int(t) - int(item["begin_ms"])
            if int(k) != expected or (last is not None and not 0 < ms - last <= 250):
                raise ValueError((folder, k, t))
            last = ms
            yield ms, cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if h.hexdigest() != item["sha256"] or last != int(item["end_ms"]) - int(item["begin_ms"]):
        raise ValueError(folder)


class Paired:
    """Tracking is identical up to this point. Policies have independent histories."""

    def __init__(self):
        self.previous = Advance()
        self.current = Selective()
        self.before = []

    def step(self, ts, d, alerts, threshold, reset=False):
        self.before = self.previous.step(ts, dict(d), list(alerts), threshold, reset)
        return self.current.step(ts, d, alerts, threshold, reset)


def evaluate(stream, det, depth):
    session = MetricSession(10, det, depth, selective=True)
    policy = Paired()
    session.recovery = policy
    events = {"v16": [], "v17": []}
    n = 0
    try:
        for ms, im in stream:
            policy.before = []
            report = session.step(im, ms / 1000)[0]
            # Outside the optional policy both outputs share the upstream result.
            old = policy.before if report.get("selective") else report["alerts"]
            for version, group in [("v16", old), ("v17", report["alerts"])]:
                for a in group:
                    if a["kind"] == COLLISION:
                        events[version].append([ms, list(a.get("image_ids", ()))])
            n += 1
    finally:
        session.close()
        stream.close()
    return dict(
        frames=n, last_ms=ms, **{k: json.dumps(v, separators=(",", ":")) for k, v in events.items()}
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=["carmel", "seattle"])
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--count", type=int, default=1)
    a = p.parse_args()
    if not 0 <= a.index < a.count:
        p.error("Invalid shard")
    cv2.setNumThreads(1)
    det = WorldDetector(threads=2)
    depth = MetricDepth()
    paths = {v.name: v for v in a.folder.rglob("*.avi")} if a.group == "seattle" else {}
    with a.output.open("w") as f:
        w = csv.DictWriter(
            f, fieldnames=["name", "frames", "last_ms", "v16", "v17"], lineterminator="\n"
        )
        w.writeheader()
        for item in rows(ROOT / (a.group + ".csv"))[a.index :: a.count]:
            name = item["name"]
            stream = (
                seattle(paths[name], item)
                if a.group == "seattle"
                else carmel(a.folder / name, item)
            )
            result = evaluate(stream, det, depth)
            w.writerow(dict(name=name, **result))
            f.flush()
            print(name, result["frames"], flush=True)


if __name__ == "__main__":
    main()
