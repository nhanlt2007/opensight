"""Extract timestamped pre-impact motion, never consume the crash frame."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from opensight.conflict import MotionHistory

from .cohort import cohorts


def extract(path, row, dest):
    cap = cv2.VideoCapture(str(path))
    history = MotionHistory()
    times, features = [], []
    impact = int(row["accident_frame"])
    try:
        for i in range(impact + 1):
            if not cap.grab():
                raise ValueError(f"Truncated {path}")
            ts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if i == impact:
                break
            if ts < float(row["accident_time"]) - 6.5:
                continue
            ok, image = cap.retrieve()
            if not ok:
                raise ValueError(path)
            state = history.update(image, ts)
            if state is not None:
                times.append(ts)
                features.append(np.rint(state[-3:].clip(-3.95, 3.95) * 32).astype(np.int8))
            elif len(history.history) and history.last == ts:
                times.append(ts)
                features.append(np.rint(history.history[-1].clip(-3.95, 3.95) * 32).astype(np.int8))
        if abs(ts - float(row["accident_time"])) > 0.05:
            raise ValueError(path)
        np.savez(dest, times=times, impact=ts, features=features)
    finally:
        cap.release()


def prepare(root, cache, rows):
    cv2.setNumThreads(1)
    cache.mkdir(exist_ok=True, parents=True)
    for row in rows:
        path = root / Path(row["path"]).name
        dest = cache / (path.stem + ".npz")
        if path.exists() and not dest.exists():
            extract(path, row, dest)
            print(path.name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("cache", type=Path)
    args = p.parse_args()
    prepare(args.root, args.cache, cohorts(args.root)[0])
