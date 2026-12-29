"""Paired video replay for the 0.14 release. Labels stay outside the session."""

import argparse
import csv
import hashlib
import time
from pathlib import Path

import cv2
from opensight.alerts import COLLISION
from opensight.bev_3d import MetricDepth
from opensight.metric import MetricSession
from opensight.realtime import WorldDetector

from .pair_report import rows

ROOT = Path(__file__).parent / "v14"


def plan(group):
    if group == "normal":
        return [a for a in rows(ROOT.parent / "v13/round_plan.csv") if a["group"] == "A"]
    if group == "check":
        return rows(ROOT.parent / "v13/check.csv")
    if group == "highway":
        return [a for a in rows(ROOT.parent / "v10/final/manifest.csv") if a["group"] != "fresh"]
    return rows(ROOT / (group + ".csv"))


def replay(path, item, group, det, depth, baseline):
    if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError(path)
    cap = cv2.VideoCapture(str(path))
    opts = {"recovery": not baseline}
    session = MetricSession(cap.get(5), det, depth, **opts)
    start = float(item.get("start") or 0)
    end = float(item.get("end") or 0)
    incident = group in ("holdout", "check")
    n = late = 0
    times = []
    try:
        begin = time.perf_counter_ns()
        while True:
            t = time.perf_counter_ns()
            ok, image = cap.read()
            if not ok:
                break
            ts = cap.get(0) / 1000
            if incident and ts > end + 0.5 or group in ("controls", "openings") and ts >= 3:
                break
            if incident and image.shape[1] > 1280:
                image = cv2.resize(image, (1280, round(image.shape[0] * 1280 / image.shape[1])))
            report = session.step(image, ts)[0]
            for a in report["alerts"]:
                if a["kind"] == COLLISION:
                    times.append((ts, a["source"] == "image_pair", a.get("recovered", False)))
            n += 1
            late += int((time.perf_counter_ns() - t) * 60 > 10**9)
        elapsed = time.perf_counter_ns() - begin
        if (
            not n
            or incident
            and report["time_s"] + 0.1 < start
            or group in ("controls", "openings")
            and not ok
            or group in ("normal", "highway")
            and abs(n - cap.get(7)) > 2
        ):
            raise ValueError(path)
    finally:
        session.close()
        cap.release()
    return (
        {
            "name": path.name,
            "frames": n,
            "last_s": report["time_s"],
            "alarms": len(times),
            "pairs": sum(p for _, p, _ in times),
            "added": sum(v for _, _, v in times),
            "window": int(incident and any(start - 1.5 <= t <= end for t, _, _ in times)),
            "early": int(incident and any(start - 1.5 <= t < start for t, _, _ in times)),
            "pair_window": int(
                incident and any(start - 1.5 <= t <= end and p for t, p, _ in times)
            ),
            "opening": int(any(t < 3 for t, _, _ in times)) if start >= 5 else "",
        },
        elapsed,
        late,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "group", choices=["holdout", "check", "normal", "highway", "controls", "openings"]
    )
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--v13", action="store_true")
    p.add_argument("--timing", action="store_true")
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--count", type=int, default=1)
    a = p.parse_args()
    if not 0 <= a.index < a.count or a.timing and a.count != 1:
        p.error("bad shard")
    cv2.setNumThreads(1)
    det = WorldDetector(threads=4 if a.timing else 2)
    depth = MetricDepth()
    with a.output.open("w") as stream:
        for i, item in enumerate(plan(a.group)[a.index :: a.count]):
            row, elapsed, late = replay(a.folder / item["name"], item, a.group, det, depth, a.v13)
            if a.timing:
                row.update(elapsed_ns=elapsed, late=late, fps=row["frames"] * 1e9 / elapsed)
            if not i:
                w = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
                w.writeheader()
            w.writerow(row)
            stream.flush()
            print(i, row["name"], row["frames"], flush=True)
