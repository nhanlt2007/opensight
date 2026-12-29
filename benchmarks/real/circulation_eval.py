"""Replay Roundabout-TAU at source cadence. Labels are for scoring only."""

import argparse
import csv
import hashlib
from pathlib import Path

import cv2
from opensight.alerts import COLLISION
from opensight.bev_3d import MetricDepth
from opensight.metric import MetricSession
from opensight.realtime import WorldDetector

from .pair_report import rows

ROOT = Path(__file__).parent / "v13"


def evaluate(item, path, detector, depth, mode):
    if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError(path)
    normal = item["group"] == "A"
    cap = cv2.VideoCapture(str(path))
    session = MetricSession(
        cap.get(5),
        detector,
        depth,
        recovery=False,
        **({"circulation": False} if mode == "v12" else {"roundabout": mode == "roundabout"}),
    )
    times = []
    n = pairs = strict = 0
    start = float(item["start"] or 0)
    end = float(item["end"] or 0)
    try:
        while True:
            ok, im = cap.read()
            if not ok:
                break
            ts = cap.get(0) / 1000
            if not normal and ts > end + 0.5:
                break
            if not normal and im.shape[1] > 1280:
                im = cv2.resize(im, (1280, round(1280 * im.shape[0] / im.shape[1])))
            report = session.step(im, ts)[0]
            n += 1
            strict += int(report.get("circulating", False))
            for a in report["alerts"]:
                if a["kind"] == COLLISION:
                    times.append(ts)
                    pairs += int(a["source"] == "image_pair")
    finally:
        session.close()
        cap.release()
    if not n:
        raise ValueError(path)
    result = {
        "name": path.name,
        "frames": n,
        "last_s": report["time_s"],
        "alarms": len(times),
        "pair_alarms": pairs,
        "strict_samples": strict,
        "window": int(not normal and any(start - 1.5 <= t <= end for t in times)),
        "early": int(not normal and any(start - 1.5 <= t < start for t in times)),
    }
    if "dev" not in item:
        result["first_3s"] = int(any(t < 3 for t in times))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("normal", "round", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--mode", choices=("v12", "auto", "roundabout"), default="auto")
    p.add_argument("--check", action="store_true", help="Score the separate category C collection")
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--count", type=int, default=1)
    a = p.parse_args()
    if not 0 <= a.index < a.count:
        p.error("bad shard")
    cv2.setNumThreads(1)
    detector = WorldDetector(threads=2)
    depth = MetricDepth()
    plan = [x for x in rows(ROOT / "round_plan.csv") if x["group"] != "learn"]
    if a.check:
        plan = rows(ROOT / "check.csv")
    with a.output.open("w") as f:
        for i, item in enumerate(plan[a.index :: a.count]):
            result = evaluate(
                item,
                (a.normal if item["group"] == "A" else a.round) / item["name"],
                detector,
                depth,
                a.mode,
            )
            if not i:
                writer = csv.DictWriter(f, fieldnames=list(result), lineterminator="\n")
                writer.writeheader()
            writer.writerow(result)
            f.flush()
            print(i, item["name"], result["frames"], flush=True)
