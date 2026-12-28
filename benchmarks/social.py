"""Exact timings for the published 128-center workload and the calibrated CCTV tracker."""

import argparse
import json
import time
from pathlib import Path
from statistics import median

from opensight import ConformalTracker
from opensight.metric import error_bank

from .motion import crossing, trials


def run(dest, mode):
    if mode in ("metric50", "rear50"):
        tracker = ConformalTracker.metric(dt=1 / 25, steps=50, gate=8)
        errors, speeds = error_bank(25, with_speed=True)
        tracker.calibrate(errors, gamma=0.02, speeds=speeds)
    elif mode == "legacy":
        tracker = ConformalTracker(gate=8)
        tracker.calibrate([e.tolist() for e, _ in trials(100, 999, tracker)])
    else:
        # Additional stress test at 2.5 seconds, beyond the 2s calibration bank.
        # Carry forward the last error only for timing, never for coverage.
        tracker = ConformalTracker.metric(dt=1 / 30, steps=75, gate=8)
        errors, speeds = error_bank(30, with_speed=True)
        tracker.calibrate([row + [row[-1]] * 15 for row in errors], gamma=0.02, speeds=speeds)
    runs = []
    frames = list(crossing()) if mode != "metric50" else None
    eligible = {i: 0.0 for i in range(1, 129)}
    for trial in range(3):
        tracker.reset()
        samples = []
        counts = []
        for i, points in enumerate(frames if frames is not None else crossing()):
            start = time.perf_counter_ns()
            frame = tracker.update(points)
            if mode == "rear50":
                frame.rear_conflicts(eligible)
            elapsed = time.perf_counter_ns() - start
            if i >= 60:
                samples.append(elapsed)
                counts.append(len(frame.tracks))
                if mode == "rear50" and set(eligible) != {s[0] for s in frame.tracks}:
                    raise RuntimeError("Unexpected vehicle IDs")
        if len(samples) != 600 or min(counts) != 128 or max(counts) != 128:
            raise RuntimeError("Unexpected workload")
        print(
            mode,
            trial,
            len(samples),
            sum(samples),
            len(samples) * 10**9 / sum(samples),
            min(counts),
            max(counts),
        )
        runs.append(samples)
    print(mode, "median FPS", median(len(row) * 10**9 / sum(row) for row in runs))
    (dest / (mode + ".json")).write_text(json.dumps(runs) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    args.dest.mkdir(exist_ok=True, parents=True)
    for mode in ("legacy", "metric", "metric50", "rear50"):
        run(args.dest, mode)
