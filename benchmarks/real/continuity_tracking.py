"""Audit ID continuity across overlapping boxes with real MOT and UA-DETRAC labels."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import cv2
from opensight.bev_3d import MetricDepth
from opensight.evaluation import match
from opensight.metric import MetricSession
from opensight.realtime import WorldDetector
from opensight.vision import Detection

from .episodes_eval import Episodes
from .small_eval import overlap
from .temporal_eval import camera

POLICIES = {"before": {"foresight": True, "check_paths": True}, "after": {"continuity": True}}
FIELDS = ("truth", "matched", "pairs", "both", "stable", "switches")


def labels(data):
    boxes = defaultdict(dict)
    conflicts = set()
    for line in csv.reader(data.decode().splitlines()):
        k, i, x, y, w, h = map(int, line[:6])
        if k < 1:
            continue
        if i in boxes[k]:
            conflicts.add((k, i))
        boxes[k][i] = (x, y, x + w, y + h)
    for k, i in conflicts:
        del boxes[k][i]
    return boxes


def replay(path, truth, det, depth, policy, visits):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(5)
    session = MetricSession(fps, det, depth, **policy)
    counts = Counter()
    last = {}
    try:
        for k in range(1, max(truth) + 1):
            ok, im = cap.read()
            if not ok:
                raise EOFError(path)
            h, w = im.shape[:2]
            if w > 1280:
                im = cv2.resize(im, (1280, round(h * 1280 / w)))
            tracks = session.step(im, (k - 1) / fps)[0]["image_tracks"]
            gt = truth[k]
            regions = [
                Detection("vehicle", 1.0, tuple(v * s for v, s in zip(r["box"], (w, h, w, h))))
                for r in tracks
            ]
            assigned = match(regions, gt)
            ids = {i: tracks[j]["id"] for j, i in assigned.items()}
            same = {i for i, v in ids.items() if last.get(i) == (k - 1, v)}
            pairs = [
                {i, j}
                for i, j in combinations(gt, 2)
                if overlap(gt[i], [gt[j]]) or overlap(gt[j], [gt[i]])
            ]
            visits(k, gt, ids, pairs)
            inferred = {j for j, r in enumerate(tracks) if r.get("extrapolated")}
            counts.update(
                truth=len(gt),
                matched=len(ids),
                pairs=len(pairs),
                both=sum(p <= ids.keys() for p in pairs),
                stable=sum(p <= same for p in pairs),
                inferred=len(inferred),
                inferred_hits=len(inferred & assigned.keys()),
                switches=sum(
                    i in last and k - last[i][0] <= 0.5 * fps and last[i][1] != v
                    for i, v in ids.items()
                ),
            )
            last.update({i: (k, v) for i, v in ids.items()})
        return counts
    finally:
        cap.release()
        session.close()


def run(a):
    cv2.setNumThreads(1)
    det = WorldDetector(threads=2)
    depth = MetricDepth()
    with a.output.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["name", "mode", "frames", "sha256", *FIELDS, "inferred", "inferred_hits", "episodes"]
        )
        with ZipFile(a.folder / "Vehicle_Tracking.zip") as z:
            for name in ("AICC22-Custom", "VNTraffic"):
                data = z.read(f"{name}/{name}_GroundTruth.txt")
                truth = labels(data)
                path = a.folder / (name + ".mp4")
                raw = z.read(f"{name}/{name}_Original-video.mp4")
                if not path.exists():
                    path.write_bytes(raw)
                if raw != path.read_bytes():
                    raise ValueError(name)
                digest = hashlib.sha256(raw + data).hexdigest()
                for mode, policy in POLICIES.items():
                    visits = Episodes()
                    c = replay(path, truth, det, depth, policy, visits)
                    writer.writerow(
                        [
                            name,
                            mode,
                            max(truth),
                            digest,
                            *[c[k] for k in FIELDS],
                            c["inferred"],
                            c["inferred_hits"],
                            json.dumps(visits.complete),
                        ]
                    )
                    print(name, mode, c, flush=True)
                    f.flush()
        for path in sorted(a.detrac.glob("detrac_*")):
            visits = Episodes()
            rr = list(camera(path, det, depth, POLICIES["after"], 751, observe=visits))
            writer.writerow(
                [
                    path.name,
                    "after",
                    len(rr),
                    rr[-1]["sha256"],
                    *[sum(r[k] for r in rr) for k in FIELDS],
                    "",
                    "",
                    json.dumps(visits.complete),
                ]
            )
            f.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "detrac", "output"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
