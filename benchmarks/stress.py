"""Long run with periodic dropouts. Peak RSS is available on macOS and Linux."""

import gc
import sys
import time

from opensight import ConformalTracker


def peak():
    if sys.platform not in {"linux", "darwin"}:
        return "RSS unavailable"
    import resource

    units = 1024**2 if sys.platform == "darwin" else 1024
    return f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / units:.1f} MiB peak"


def main():
    tracker = ConformalTracker(gate=8)
    pts = [(float(i % 32) * 30, float(i // 32) * 30) for i in range(512)]
    start = time.perf_counter()
    for i in range(10000):
        centers = [] if i % 313 == 312 else [(u + 0.5 * i, v) for u, v in pts]
        frame = tracker.update(centers)
        if i % 1000 == 999:
            gc.collect()
            ids = [row[0] for row in frame.tracks]
            assert ids == list(range(1, 513))
            print(
                f"{i + 1} frames, {len(ids)} tracks, {peak()}, {time.perf_counter() - start:.2f} s"
            )


if __name__ == "__main__":
    main()
