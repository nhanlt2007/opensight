"""Count simultaneous matches and consistent identities for overlapping UA-DETRAC pairs."""

import argparse
import csv
import hashlib
from itertools import combinations
from pathlib import Path

import cv2
from opensight.alerts import COLLISION
from opensight.bev_3d import MetricDepth
from opensight.evaluation import match
from opensight.metric import MetricSession
from opensight.realtime import WorldDetector
from opensight.vision import Detection

from benchmarks.detrac import annotations

from .small_eval import overlap

SCENES = (
    2,
    4,
    6,
    8,
    10,
    12,
    14,
    16,
    18,
    20,
    22,
    26,
    28,
    30,
    34,
    38,
    40,
    42,
    46,
    50,
    52,
    54,
    56,
    60,
)


def evaluate(folder, detector, depth, v10, attribution=False, circulation=False, recovery=False):
    truth = annotations(folder)
    session = MetricSession(
        25,
        detector,
        depth,
        recovery=recovery,
        bridge=not v10,
        attribution=attribution,
        circulation=circulation,
    )
    last = {}
    digest = hashlib.sha256((folder / "annotations.csv").read_bytes())
    try:
        for n in range(1, 126):
            path = folder / f"image{n:06d}.jpg"
            digest.update(path.read_bytes())
            image = cv2.imread(str(path))
            if image is None or image.shape[:2] != (540, 960):
                raise ValueError(path)
            report = session.step(image, (n - 1) / 25)[0]
            tracks = report["image_tracks"]
            detections = [
                Detection("car", 1.0, tuple(v * k for v, k in zip(t["box"], (960, 540, 960, 540))))
                for t in tracks
            ]
            gt = truth[n]
            hits = match(detections, gt)
            ids = {i: tracks[j]["id"] for j, i in hits.items()}
            same = {i for i, t in ids.items() if i in last and last[i] == (n - 1, t)}
            pairs = [
                (i, j)
                for i, j in combinations(gt, 2)
                if overlap(gt[i], [gt[j]]) or overlap(gt[j], [gt[i]])
            ]
            both = sum(i in ids and j in ids for i, j in pairs)
            stable = sum(i in same and j in same for i, j in pairs)
            links = sum(i in last and n - last[i][0] <= 12 for i in ids)
            switches = sum(
                i in last and n - last[i][0] <= 12 and last[i][1] != t for i, t in ids.items()
            )
            last.update({i: (n, t) for i, t in ids.items()})
            yield {
                "scene": folder.name,
                "frame": n,
                "truth": len(gt),
                "predicted": len(tracks),
                "matched": len(hits),
                "pairs": len(pairs),
                "both": both,
                "stable": stable,
                "links": links,
                "switches": switches,
                "bridged": sum(bool(t.get("bridged")) for t in tracks),
                "bridge_matches": sum(bool(tracks[j].get("bridged")) for j in hits),
                "alarms": sum(a["kind"] == COLLISION for a in report["alerts"]),
                "sha256": digest.hexdigest() if n == 125 else "",
            }
    finally:
        session.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--v10", action="store_true")
    p.add_argument("--v12", action="store_true")
    p.add_argument("--v13", action="store_true")
    p.add_argument("--v14", action="store_true")
    a = p.parse_args()
    if sum((a.v10, a.v12, a.v13, a.v14)) > 1:
        p.error("Select one version")
    cv2.setNumThreads(1)
    detector, depth = WorldDetector(threads=2), MetricDepth()
    with a.out.open("w") as f:
        writer = None
        for scene in SCENES:
            (folder,) = a.root.glob(f"detrac_{scene}_MVI_*")
            for row in evaluate(
                folder, detector, depth, a.v10, a.v12 or a.v13 or a.v14, a.v13 or a.v14, a.v14
            ):
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
            f.flush()
            print(folder.name, flush=True)
