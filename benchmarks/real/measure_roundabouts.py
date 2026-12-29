"""Time every tenth full normal recording in release manifest order."""

import argparse
import csv
import hashlib
import statistics
import sys
import time
from pathlib import Path

import cv2
from opensight.alerts import COLLISION
from opensight.bev_3d import MetricDepth
from opensight.metric import MetricSession
from opensight.realtime import WorldDetector

from .circulation_eval import ROOT, rows


def measure(source):
    cv2.setNumThreads(1)
    detector = WorldDetector()
    depth = MetricDepth()
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(
        [
            "name",
            "width",
            "height",
            "frames",
            "elapsed_ns",
            "fps",
            "alarms",
            "over_budget",
            "p95_ms",
        ]
    )
    elapsed = 0
    ticks = []
    normal = [r for r in rows(ROOT / "round_plan.csv") if r["group"] == "A"]
    expected = {r["name"]: r for r in rows(ROOT / "round_auto.csv")}
    for row in normal[::10]:
        path = source / row["name"]
        ref = expected[path.name]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(path)
        cap = cv2.VideoCapture(str(path))
        session = MetricSession(cap.get(5), detector, depth, recovery=False)
        events = 0
        times = []
        try:
            start = time.perf_counter_ns()
            for _ in range(int(ref["frames"])):
                t = time.perf_counter_ns()
                ok, image = cap.read()
                if not ok:
                    raise ValueError(path)
                report = session.step(image, cap.get(0) / 1000)[0]
                events += sum(a["kind"] == COLLISION for a in report["alerts"])
                times.append(time.perf_counter_ns() - t)
            duration = time.perf_counter_ns() - start
            if events != int(ref["alarms"]) or cap.grab():
                raise ValueError(path)
        finally:
            session.close()
            cap.release()
        out.writerow(
            [
                path.name,
                image.shape[1],
                image.shape[0],
                len(times),
                duration,
                len(times) * 10**9 / duration,
                events,
                sum(dt * 60 > 10**9 for dt in times),
                statistics.quantiles(times, n=100, method="inclusive")[94] / 1e6,
            ]
        )
        sys.stdout.flush()
        elapsed += duration
        ticks.extend(times)
    print(
        "frames",
        len(ticks),
        "elapsed_ns",
        elapsed,
        "fps",
        len(ticks) * 10**9 / elapsed,
        "late",
        sum(dt * 60 > 10**9 for dt in ticks),
        "p95_ms",
        statistics.quantiles(ticks, n=100, method="inclusive")[94] / 1e6,
        file=sys.stderr,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    measure(p.parse_args().source)
