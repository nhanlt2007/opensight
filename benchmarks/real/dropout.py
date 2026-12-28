"""Controlled observation gaps on real, annotated video. No image pixels are synthesized."""

import argparse
import csv
from pathlib import Path

import cv2
from opensight.evaluation import match
from opensight.participants import VEHICLES, ImageTracks
from opensight.pipeline import Keyframes
from opensight.realtime import WorldDetector
from opensight.visibility import signatures

from benchmarks.detrac import annotations


def replay(frames, target, recover):
    tracker = ImageTracks(recover=recover)
    source = None
    switched = False
    for i, (rows, colors, matches) in enumerate(frames):
        hidden = 5 <= i < len(frames) - 1
        keep = [j for j in range(len(rows)) if not hidden or matches.get(j) != target]
        tracks = tracker.update(
            i / 25,
            [rows[j] for j in keep],
            {k: colors[j] for k, j in enumerate(keep) if j in colors},
        )
        associated = {t: matches.get(keep[k]) for t, k in tracks.items()}
        if i == 4:
            source = next(t for t, vehicle in associated.items() if vehicle == target)
        if i > 4 and associated.get(source) not in (None, target):
            switched = True
    if switched:
        return "swapped"
    return "recovered" if associated.get(source) == target else "lost"


def evaluate(folder, detector):
    truth = annotations(folder)
    flow = Keyframes(detector)
    frames = []
    for i in range(1, 201):
        image = cv2.imread(str(folder / f"image{i:06d}.jpg"))
        if image is None:
            raise ValueError(folder)
        h, w = image.shape[:2]
        boxes = [b for b in flow(image) if b.label in VEHICLES]
        rows = [(b.label, b.score, *[v / s for v, s in zip(b.xyxy, (w, h, w, h))]) for b in boxes]
        frames.append((rows, signatures(rows, image), match(boxes, truth[i])))
    for start in range(0, 181, 20):
        for missing in (4, 8, 11):
            seq = frames[start : start + 6 + missing]
            # Only mask stable, matched tracks. Require a real match on every frame.
            targets = set.intersection(*(set(m.values()) for _, _, m in seq))
            for target in sorted(targets):
                yield [
                    folder.name,
                    start + 5,
                    target,
                    missing,
                    replay(seq, target, False),
                    replay(seq, target, True),
                ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    detector = WorldDetector(threads=2)
    with args.output.open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["scene", "last_frame", "target", "missing", "v08", "v09"])
        for name in ("detrac_13_MVI_20065", "detrac_15_MVI_39771", "detrac_24_MVI_40141"):
            writer.writerows(evaluate(args.root / name, detector))
