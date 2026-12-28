"""Vehicle instance matching on contiguous UA-DETRAC video frames."""

import argparse
import csv
import hashlib
from pathlib import Path

import cv2
from opensight.conflict import ConflictNet
from opensight.evaluation import match
from opensight.participants import Participants
from opensight.pipeline import Keyframes
from opensight.realtime import WorldDetector
from opensight.vision import Detection

from benchmarks.detrac import annotations


def overlap(box, others):
    l, t, r, b = box
    area = (r - l) * (b - t)
    return any(
        max(0, min(r, u) - max(l, x)) * max(0, min(b, v) - max(t, y)) >= 0.2 * area
        for x, y, u, v in others
    )


def evaluate(folder, detector, limit=200):
    gt = annotations(folder)
    flow = Keyframes(detector)
    net = ConflictNet(braking=True)
    versions = {"v08": Participants(detector), "v09": Participants(detector, enhanced=True)}
    last = {name: {} for name in versions}
    digest = hashlib.sha256((folder / "annotations.csv").read_bytes())
    for i in range(1, limit + 1):
        path = folder / f"image{i:06d}.jpg"
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(path)
        digest.update(path.read_bytes())
        h, w = image.shape[:2]
        ts = (i - 1) / 25
        base = flow(image)
        due = net.history.due is None or ts + 1e-6 >= net.history.due
        peaks = net.step(image, ts) if due else []
        truth = gt[i]
        small = {k for k, (_, t, _, b) in truth.items() if b - t < 32}
        crowded = {
            k for k, a in truth.items() if overlap(a, (b for j, b in truth.items() if j != k))
        }
        for name, observer in versions.items():
            detail, _ = observer.step(ts, image, flow.previous, base, {}, peaks, due, 1.5)
            tracks = detail["image_tracks"]
            regions = [
                Detection("car", 1.0, tuple(v * s for v, s in zip(t["box"], (w, h, w, h))))
                for t in tracks
            ]
            matches = match(regions, truth)
            matched = set(matches.values())
            changes = links = 0
            for j, k in matches.items():
                tid = tracks[j]["id"]
                if k in last[name] and i - last[name][k][0] <= 12:
                    links += 1
                    changes += last[name][k][1] != tid
                last[name][k] = (i, tid)
            yield [
                folder.name,
                i,
                name,
                len(truth),
                len(regions),
                len(matched),
                len(small),
                len(small & matched),
                len(crowded),
                len(crowded & matched),
                links,
                changes,
            ]
    print(folder.name, digest.hexdigest(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    cv2.setNumThreads(1)
    detector = WorldDetector(threads=2)
    with args.out.open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "scene",
                "frame",
                "model",
                "truth",
                "predicted",
                "matched",
                "small",
                "small_matched",
                "overlap",
                "overlap_matched",
                "links",
                "switches",
            ]
        )
        for folder in ("detrac_13_MVI_20065", "detrac_15_MVI_39771", "detrac_24_MVI_40141"):
            writer.writerows(evaluate(args.root / folder, detector))
