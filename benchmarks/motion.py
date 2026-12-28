"""Deterministic synthetic measurements, without video decoding or detection."""

import time

import numpy as np
from opensight import ConformalTracker


def crossing():
    rng = np.random.default_rng(124)
    lanes = np.linspace(-320, 320, 64)
    for i in range(660):
        offsets = (i - 330) * np.linspace(0.9, 1.3, 64)
        points = np.vstack(
            (np.column_stack((offsets, lanes)), np.column_stack((lanes + 0.3, -offsets)))
        )
        rng.shuffle(points)
        yield list(map(tuple, points.tolist()))


def timing(tracker):
    times = []
    counts = []
    for i, pts in enumerate(crossing()):
        start = time.perf_counter_ns()
        result = tracker.update(pts)
        elapsed = (time.perf_counter_ns() - start) / 1e6
        if i >= 60:
            times.append(elapsed)
            counts.append(len(result.tracks))
    return 1000 / np.mean(times), np.mean(times), np.percentile(times, 95), min(counts), max(counts)


def trials(seed, count, tracker):
    rng = np.random.default_rng(seed)
    t = np.arange(-59, 76)[:, None] / 30
    for _ in range(count):
        xy = t * rng.normal(0, 20, 2) + 0.5 * t**2 * rng.normal(0, 3, 2)
        noisy = xy[:60] + rng.normal(size=(60, 2))
        tracker.reset()
        for pt in noisy.tolist():
            frame = tracker.update([tuple(pt)])
        path = np.array(frame.tubes[0], dtype=float)
        yield np.linalg.norm(xy[60:] - path[:, :2], axis=1), path[:, 2]


def measure():
    tracker = ConformalTracker(gate=8)
    tracker.calibrate([err.tolist() for err, _ in trials(100, 999, tracker)])
    hits = sum(bool(np.all(e <= r)) for e, r in trials(200, 2000, tracker))
    tracker.reset()
    return timing(tracker), hits


if __name__ == "__main__":
    speed, hits = measure()
    fps, mean, p95, minimum, maximum = speed
    print(
        f"128 centers / 75 steps: {fps:.1f} FPS, mean {mean:.4f} ms, p95 {p95:.4f} ms, tracks {minimum}-{maximum}"
    )
    print(f"Simultaneous coverage: {hits}/2000 ({hits / 20:.2f}%)")
