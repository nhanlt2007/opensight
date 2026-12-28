"""Build a cache of real pre-impact candidate features. No impact frame enters the model."""

import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np
from opensight.conflict import ConflictNet
from opensight.context import patch

from benchmarks.real.cohort import cohorts
from benchmarks.real.context_data import manifest


def extract(path, row, out, model, full=False):
    model.previous = []
    for m in model.history, model.zoom:
        m.history.clear()
        m.prev = m.due = m.last = None
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(path)
    stop = int(row["accident_frame"]) if row else int(cap.get(7))
    data = []
    stats = []
    for i in range(stop):
        if not cap.grab():
            if not row and i >= stop - 2 and i:
                break
            raise ValueError(path)
        t = cap.get(0) / 1000
        if row and not full and t < float(row["accident_time"]) - 7.5:
            continue
        ok, im = cap.retrieve()
        if not ok:
            raise ValueError(path)
        peaks = model.step(im, t)
        if not peaks:
            continue
        a, b = [np.concatenate(m.history) for m in (model.history, model.zoom)]
        for z in peaks:
            u, v = z["point"]
            if z["logit"] < 0:
                continue
            data.append(np.rint(patch(a, b, (u, v)).clip(-3.95, 3.95) * 32).astype(np.int8))
            stats.append([t, u, v, z["score"], z["logit"], z.get("convergence", 0.0)])
    if row:
        if not cap.grab():
            raise ValueError(path)
        impact = cap.get(0) / 1000
        if abs(impact - float(row["accident_time"])) > 0.05:
            raise ValueError(path)
    else:
        impact = 0
    cap.release()
    bounds = [float(row[k]) for k in ("x1", "y1", "x2", "y2")] if row else []
    np.savez(
        out,
        stats=np.asarray(stats).reshape(-1, 6),
        data=np.asarray(data, dtype=np.int8).reshape(-1, 48, 24, 24),
        impact=impact,
        box=bounds,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("kind", choices=("train", "hard", "old", "normal"))
    args = p.parse_args()
    root, cache, kind = args.root, args.cache, args.kind
    if kind == "old":
        _, original, transfer = cohorts(root)
        rows = [(root / Path(r["path"]).name, r) for r in original + transfer]
    elif kind in ("hard", "normal"):
        rows = []
        for item in manifest():
            if item["group"] != kind:
                continue
            path = root / item["name"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError(path)
            rows.append((path, None))
    else:
        rows = [(root / Path(r["path"]).name, r) for r in cohorts(root)[0][40:]]
    cv2.setNumThreads(1)
    model = ConflictNet()
    cache = cache / kind
    cache.mkdir(exist_ok=True, parents=True)
    for i, (path, row) in enumerate(rows):
        out = cache / (path.stem + ".npz")
        if out.exists():
            continue
        extract(path, row, out, model, full=kind == "old")
        print(i + 1, path.stem, flush=True)


if __name__ == "__main__":
    main()
