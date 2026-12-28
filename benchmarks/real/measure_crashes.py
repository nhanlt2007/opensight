"""From the checkout, pass directory containing fresh MP4s and shipped fresh.csv.
Time full decoded frames to guarded reports, excluding session setup, rendering and disk output.
"""

import csv
import statistics
import sys
import time
from pathlib import Path

import cv2
from opensight.alerts import COLLISION
from opensight.bev_3d import MetricDepth
from opensight.metric import MetricSession
from opensight.realtime import WorldDetector

cv2.setNumThreads(1)
root = Path(sys.argv[1])
with Path(sys.argv[2]).open() as f:
    plan = list(csv.DictReader(f))
detector = WorldDetector()
depth = MetricDepth()
log = csv.writer(sys.stdout, lineterminator="\n")
log.writerow(
    [
        "clip",
        "width",
        "height",
        "frames",
        "elapsed_ns",
        "fps",
        "collision_events",
        "over_budget",
        "p95_ms",
    ]
)
total = elapsed = over = 0
throughput = []
all_ticks = []
for row in plan:
    cap = cv2.VideoCapture(str(root / (row["clip"] + ".mp4")))
    count = int(row["frames"])
    ticks = []
    session = MetricSession(cap.get(5), detector, depth)
    events = 0
    try:
        begin = time.perf_counter_ns()
        for i in range(count):
            start = time.perf_counter_ns()
            ok, im = cap.read()
            if not ok:
                raise ValueError(row["clip"])
            report = session.step(im, cap.get(0) / 1000)[0]
            events += sum(a["kind"] == COLLISION for a in report["alerts"])
            ticks.append(time.perf_counter_ns() - start)
        ns = time.perf_counter_ns() - begin
    finally:
        session.close()
        cap.release()
    if events != int(row["guarded_events"]):
        raise ValueError((row["clip"], events))
    fps = count * 10**9 / ns
    late = sum(t * 60 > 10**9 for t in ticks)
    log.writerow(
        [
            row["clip"],
            row["width"],
            row["height"],
            count,
            ns,
            fps,
            events,
            late,
            statistics.quantiles(ticks, n=100, method="inclusive")[94] / 1e6,
        ]
    )
    sys.stdout.flush()
    total += count
    elapsed += ns
    over += late
    throughput.append(fps)
    all_ticks.extend(ticks)
print(
    "frames",
    total,
    "elapsed_ns",
    elapsed,
    "fps",
    total * 10**9 / elapsed,
    "clips above 60 FPS",
    sum(x > 60 for x in throughput),
    "of",
    len(throughput),
    "late frames",
    over,
    "p95_ms",
    statistics.quantiles(all_ticks, n=100, method="inclusive")[94] / 1e6,
    file=sys.stderr,
)
